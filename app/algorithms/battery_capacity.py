#!/usr/bin/env python3
"""
NETRA V4+ battery + launchpad system (hackathon build)
  1. Battery SoC estimator  (coulomb counting + voltage correction + temperature/health)
  2. Launchpad go/no-go     (consumes battery %, wind, altitude, mass, mission energy)
  3. In-flight RTH trigger  (return-to-home when energy to get home hits the floor)
  4. Flight simulator       (a 'true' pack that differs from the model, with sensor noise)

Run:  python netra_system.py                      # normal mission
      python netra_system.py --mission-km 9 --loiter-min 25          # expect NO-GO
      python netra_system.py --mission-km 9 --loiter-min 25 --force  # fly anyway -> RTH
Battery constants are ASSUMPTIONS (pack is not public): calibrate from real logs.
"""
import argparse, math, random, json

# ============================ CONFIG ============================
CELLS, CAP_WH, R_INT = 6, 300.0, 0.060       # 6S pack, nominal Wh, pack resistance (ohm)
RESERVE, FLOOR, LAUNCH_MIN_SOC = 0.20, 0.10, 0.95   # plan reserve / in-flight floor / min SoC to launch
P_HOVER_REF, REF_MASS = 300.0, 5.5           # hover W at 5.5 kg, sea level, 15 C
V_AIR, MAX_WIND = 12.0, 10.0                 # cruise airspeed m/s ; 36 km/h = 10 m/s
MAX_MASS, MAX_ALT, MAX_RANGE_KM = 6.0, 800.0, 10.0
TEMP_LIMITS = (-10.0, 45.0)
CELL_MIN_LOADED_V = 3.30                     # emergency-land threshold per cell under load
LAND_S = 30.0                                # take-off or landing hover time (s)

OCV = [(3.00, 0.00), (3.30, 0.05), (3.50, 0.15), (3.60, 0.30), (3.70, 0.45),
       (3.80, 0.60), (3.92, 0.75), (4.05, 0.90), (4.20, 1.00)]        # per-cell open-circuit V -> SoC
TEMP = [(-20, 0.60), (-10, 0.72), (0, 0.84), (10, 0.93), (25, 1.00)]  # usable-capacity factor

# ============================ HELPERS ===========================
def interp(x, tbl):
    if x <= tbl[0][0]: return tbl[0][1]
    if x >= tbl[-1][0]: return tbl[-1][1]
    for (x0, y0), (x1, y1) in zip(tbl, tbl[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

def air_density(alt_m, temp_c):
    p = 101325 * (1 - 2.25577e-5 * alt_m) ** 5.25588
    return p / (287.05 * (temp_c + 273.15))

# ====================== 1. BATTERY ESTIMATOR ====================
class Battery:
    def __init__(self, rest_voltage, soh=1.0):
        self.soh, self.soc = soh, interp(rest_voltage / CELLS, OCV)

    def cap_wh(self, temp_c):
        return CAP_WH * self.soh * interp(temp_c, TEMP)

    @staticmethod
    def sane(v, i, t):
        return CELLS * 2.8 <= v <= CELLS * 4.3 and -5 <= i <= 80 and -40 <= t <= 85

    def update(self, v, i, t, dt):
        self.soc -= (v * i * dt / 3600) / self.cap_wh(t)             # coulomb counting
        soc_v = interp((v + i * R_INT) / CELLS, OCV)                 # IR-compensated OCV lookup
        gain = 0.02 if abs(i) < 1.5 else 0.001                       # trust voltage more at rest
        self.soc += min(1.0, gain * dt) * (soc_v - self.soc)
        self.soc = min(1.0, max(0.0, self.soc))

    def percent(self, t):                                            # of a new pack at 25 C
        return 100 * self.soc * self.cap_wh(t) / CAP_WH

    def wh_above(self, floor, t):
        return max(0.0, self.soc - floor) * self.cap_wh(t)

# ======================== 2. POWER MODEL ========================
def power_w(mass, alt, temp, airspeed):
    rho, rho0 = air_density(alt, temp), air_density(0, 15)
    hover = P_HOVER_REF * (mass / REF_MASS) ** 1.5 * math.sqrt(rho0 / rho)
    lift = 1 - 0.15 * min(airspeed / 15, 1)                          # translational-lift saving
    drag = 0.5 * rho * 0.04 * airspeed ** 3 / 0.6                    # CdA 0.04 m2, 60% prop eff.
    return hover * lift + drag

def gs(wind, outbound):                                              # ground speed (headwind out, tailwind back)
    return max(V_AIR - wind, 3.0) if outbound else V_AIR + wind

def mission_energy_wh(mass, alt, temp, wind, km, loiter_min):
    d, p_c, p_h = km * 1000, power_w(mass, alt, temp, V_AIR), power_w(mass, alt, temp, 0)
    e = p_c * (d / gs(wind, True) + d / gs(wind, False)) / 3600
    e += p_h * loiter_min / 60 + 2 * p_h * LAND_S / 3600
    return 1.2 * e                                                   # 20 % margin

# ========================= 3. LAUNCHPAD =========================
def launchpad(bat, temp, alt, wind, mass, km, loiter_min):
    why = []
    if wind > MAX_WIND: why.append(f"wind {wind*3.6:.0f} km/h > 36 km/h limit")
    if mass > MAX_MASS: why.append(f"mass {mass} kg > 6 kg")
    if alt > MAX_ALT: why.append(f"altitude {alt:.0f} m > 800 m AGL")
    if km > MAX_RANGE_KM: why.append(f"range {km} km > 10 km")
    if not TEMP_LIMITS[0] <= temp <= TEMP_LIMITS[1]: why.append(f"temperature {temp} C outside limits")
    if bat.soc < LAUNCH_MIN_SOC: why.append(f"SoC {100*bat.soc:.0f}% < {100*LAUNCH_MIN_SOC:.0f}% launch minimum")
    need = mission_energy_wh(mass, alt, temp, min(wind, MAX_WIND), km, loiter_min)
    have = bat.wh_above(RESERVE, temp)
    if need > have: why.append(f"mission needs {need:.0f} Wh, only {have:.0f} Wh above reserve")
    p = power_w(mass, alt, temp, V_AIR)
    return {"go": not why, "reasons": why, "battery_percent": round(bat.percent(temp), 1),
            "usable_percent": round(100 * have / CAP_WH, 1), "endurance_min": round(60 * have / p, 1),
            "energy_needed_wh": round(need, 1), "energy_available_wh": round(have, 1)}


def export_battery(drone_id, bat, filename="battery_output.json", temp_c=25.0):
    """Export raw SOC and reserve-adjusted energy at ``temp_c``.

    ``temp_c`` defaults to the reference temperature for compatibility with
    existing callers that do not provide a measurement.
    """
    effective_capacity_wh = CAP_WH * bat.soh * interp(temp_c, TEMP)
    available_energy_wh = max(0.0, bat.soc - RESERVE) * effective_capacity_wh
    data = {
        "drones": [
            {
                "id": drone_id,
                "battery_pct": round(bat.soc * 100, 2),
                "soc": bat.soc,
                "capacity_wh": CAP_WH,
                "health": bat.soh,
                "temperature_c": temp_c,
                "effective_capacity_wh": round(effective_capacity_wh, 4),
                "available_energy_wh": round(available_energy_wh, 4),
                "spec": {
                    "capacity_wh": CAP_WH,
                    "health": bat.soh
                },
            }
        ]
    }
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)
    print(f"\\nBattery data exported to {filename}")


# ======================== 4. SIMULATOR ==========================
class TruePack:
    """Ground truth that differs from the model (290 Wh, 70 mOhm) so the estimator must track it."""
    def __init__(self, soc, cap=290.0, r=0.070):
        self.soc, self.cap, self.r = soc, cap, r
    def voc(self): return CELLS * interp(self.soc, [(s, v) for v, s in OCV])
    def step(self, p, temp, dt):
        v0 = self.voc()
        i = (v0 - math.sqrt(max(v0 * v0 - 4 * self.r * p, 0))) / (2 * self.r) if p > 0 else 0.5
        v = v0 - i * self.r
        self.soc -= v * i * dt / 3600 / (self.cap * interp(temp, TEMP))
        return v, i

def simulate(a):
    rng = random.Random(a.seed)
    truth = TruePack(soc=0.985)
    bat = Battery(truth.voc() + rng.gauss(0, 0.02), soh=1.0)
    mass, temp, alt, wind = a.mass, a.temp, a.alt, a.wind / 3.6
    d = launchpad(bat, temp, alt, wind, mass, a.mission_km, a.loiter_min)
    print("=== LAUNCHPAD ===")
    for k, v in d.items(): print(f"  {k:20s}: {v}")
    export_battery(a.drone_id, bat, temp_c=temp)
    if not d["go"] and not a.force:
        print("\nDECISION: NO-GO"); return
    print("\nDECISION:", "GO" if d["go"] else "NO-GO (overridden with --force)")

    phase, t, dist, hold, rth_reason, log = "takeoff", 0, 0.0, 0.0, None, []
    p_c, p_h = power_w(mass, alt, temp, V_AIR), power_w(mass, alt, temp, 0)
    print("\n=== FLIGHT ===\n  t(s) phase      dist(m)  est%  true%  V     I(A)")
    while phase != "done" and t < 7200:
        # --- vehicle behaviour ---
        if phase == "takeoff":
            speed = 0; hold += 1
            if hold >= LAND_S: phase, hold = "outbound", 0
        elif phase == "outbound":
            speed = V_AIR; dist += gs(wind, True)
            if dist >= a.mission_km * 1000: phase, hold = "loiter", 0
        elif phase == "loiter":
            speed = 0; hold += 1
            if hold >= a.loiter_min * 60: phase = "return"
        elif phase == "return":
            speed = V_AIR; dist -= gs(wind, False)
            if dist <= 0: dist, phase, hold = 0.0, "landing", 0
        else:                                                       # landing / emergency
            speed = 0; hold += 1
            if hold >= LAND_S: phase = "done"
        # --- physics + sensors ---
        p = power_w(mass, alt, temp, speed) + rng.gauss(0, 8)       # gusts
        v, i = truth.step(p, temp, 1.0)
        v_m, i_m, t_m = v + rng.gauss(0, 0.03), i + rng.gauss(0, 0.2), temp + rng.gauss(0, 0.3)
        if Battery.sane(v_m, i_m, t_m): bat.update(v_m, i_m, t_m, 1.0)
        else: print("  SENSOR FAULT: measurement rejected")
        t += 1
        # --- in-flight safety logic ---
        if phase in ("outbound", "loiter") and dist > 0:
            e_home = 1.2 * (p_c * dist / gs(wind, False) / 3600 + p_h * LAND_S / 3600)
            if e_home >= bat.wh_above(FLOOR, t_m):
                phase, rth_reason = "return", f"RTH: {e_home:.0f} Wh needed to get home, {bat.wh_above(FLOOR, t_m):.0f} Wh available"
                print(f"  [{t:5d}s] {rth_reason}")
        if v_m / CELLS < CELL_MIN_LOADED_V and phase not in ("landing", "done"):
            phase, hold = "landing", 0
            print(f"  [{t:5d}s] EMERGENCY LAND: cell voltage {v_m/CELLS:.2f} V under load")
        log.append((t, 100 * bat.soc, 100 * truth.soc))
        if t % 120 == 0 or phase == "done":
            print(f"  {t:5d} {phase:10s} {dist:7.0f}  {100*bat.soc:5.1f} {100*truth.soc:5.1f} {v_m:5.1f} {i_m:6.1f}")
        if truth.soc <= 0: print("  BATTERY DEPLETED IN FLIGHT"); break
    err = [abs(e - tr) for _, e, tr in log]
    print(f"\n=== SUMMARY ===\n  flight time        : {t/60:.1f} min\n  final true SoC     : {100*truth.soc:.1f}%"
          f"\n  SoC estimate error : mean {sum(err)/len(err):.1f}%  max {max(err):.1f}%  (percentage points)"
          f"\n  RTH triggered      : {rth_reason or 'no'}")
    export_battery(a.drone_id, bat, temp_c=temp)
    if a.plot:
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            plt.plot([x[0]/60 for x in log], [x[1] for x in log], label="estimated")
            plt.plot([x[0]/60 for x in log], [x[2] for x in log], "--", label="true")
            plt.axhline(100*FLOOR, color="r", ls=":", label="floor"); plt.xlabel("min"); plt.ylabel("SoC %")
            plt.legend(); plt.savefig("flight_sim.png", dpi=150); print("  plot saved: flight_sim.png")
        except ImportError: print("  (pip install matplotlib for --plot)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mission-km", type=float, default=5.0)
    ap.add_argument("--loiter-min", type=float, default=15.0)
    ap.add_argument("--wind", type=float, default=18.0, help="km/h")
    ap.add_argument("--temp", type=float, default=25.0)
    ap.add_argument("--alt", type=float, default=500.0)
    ap.add_argument("--mass", type=float, default=5.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--drone-id", default="D1")
    ap.add_argument("--force", action="store_true", help="fly even if launchpad says NO-GO")
    ap.add_argument("--plot", action="store_true")
    simulate(ap.parse_args())