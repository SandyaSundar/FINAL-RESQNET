#!/usr/bin/env python3
"""
LaunchPad Algorithm - centralised multi-drone disaster-site allocation.

Operator supplies: launchpad GPS + disaster-site boundary (GPS polygon / 2-corner rectangle).
System fetches : live battery of every drone (MAVLink / HTTP fleet API / manual).

Algorithm (portion size is decided by each drone's battery and trip distance):
  1. Sort drones weakest battery -> strongest.
  2. Carve the site outward from the launchpad, nearest first.
  3. Each drone in turn takes the LARGEST strip it can finish, i.e. the biggest area where
        round trip (launch-in -> launch-out) + survey energy  <=  its usable battery
     and the farthest point is inside its range limit. Found by binary search per drone,
     so a weak drone gets a small near portion, a strong drone a bigger one further out.
  4. A drone that cannot finish even a minimal sliver is GROUNDED (swap battery).
     Drones left over once the site is fully covered are STANDBY.
     Area nobody can cover is reported as UNCOVERED.
  5. Export plan (JSON + GeoJSON).

Install: pip install shapely            (pip install pymavlink  only for MAVLink telemetry)
Run    : python launchpad.py                      (fully interactive)
         python launchpad.py --config mission.json
PLANNING AID ONLY: the pilot-in-command must verify airspace, weather and drone health.
"""
import argparse, json, math, os, sys, time, urllib.request
from dataclasses import dataclass, asdict
from typing import Optional
from shapely.geometry import Polygon, box
from shapely.affinity import rotate

R_EARTH = 6371000.0
MIN_AREA_M2 = 2000.0   # smaller than this is not worth a sortie (0.2 ha)

# ----------------------------------------------------------------------------------
# Data models
# ----------------------------------------------------------------------------------
@dataclass
class DroneSpec:
    """Replace defaults with the real spec sheet / flight-test figures of your airframe."""
    capacity_wh: float = 130.0     # battery energy at 100 %
    health: float = 0.95           # usable fraction of nominal capacity (ageing)
    cruise_speed: float = 14.0     # m/s transit
    cruise_power: float = 220.0    # W in transit
    survey_speed: float = 8.0      # m/s while sweeping
    survey_power: float = 200.0    # W while sweeping
    swath_m: float = 60.0          # ground width covered per pass (altitude + camera)
    turn_overhead: float = 1.15    # extra path for turns / overlap
    reserve_pct: float = 20.0      # never planned: landing reserve (% of capacity)
    wind_margin: float = 0.15      # extra energy fraction for wind / climb / hover
    max_range_m: float = 8000.0    # legal / radio-link limit from launchpad

@dataclass
class Drone:
    id: str
    battery_pct: float
    spec: DroneSpec
    available_energy_wh: Optional[float] = None
    temperature_c: Optional[float] = None

@dataclass
class Portion:
    geom: object                   # shapely geometry, local metres
    area: float = 0.0
    centroid: tuple = (0.0, 0.0)
    dist_m: float = 0.0            # launchpad -> centroid
    far_m: float = 0.0             # launchpad -> farthest point of the portion

# ----------------------------------------------------------------------------------
# Geo helpers (local tangent plane around launchpad, fine for site scale < ~50 km)
# ----------------------------------------------------------------------------------
class Projector:
    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = lat0, lon0
        self.k = math.cos(math.radians(lat0))
    def to_xy(self, lat, lon):
        return (R_EARTH * math.radians(lon - self.lon0) * self.k,
                R_EARTH * math.radians(lat - self.lat0))
    def to_ll(self, x, y):
        return (self.lat0 + math.degrees(y / R_EARTH),
                self.lon0 + math.degrees(x / (R_EARTH * self.k)))

def all_coords(geom):
    polys = geom.geoms if hasattr(geom, "geoms") else [geom]
    for p in polys:
        if p.geom_type == "Polygon" and not p.is_empty:
            yield from p.exterior.coords

def make_portion(g):
    c = g.centroid
    return Portion(geom=g, area=g.area, centroid=(c.x, c.y), dist_m=math.hypot(c.x, c.y),
                   far_m=max(math.hypot(x, y) for x, y in all_coords(g)))

# ----------------------------------------------------------------------------------
# Energy model
# ----------------------------------------------------------------------------------
def leg_wh(spec, d_m):
    return d_m / spec.cruise_speed * spec.cruise_power / 3600.0

def survey_path_m(spec, area_m2):
    return area_m2 / spec.swath_m * spec.turn_overhead

def survey_wh(spec, area_m2):
    return survey_path_m(spec, area_m2) / spec.survey_speed * spec.survey_power / 3600.0

def usable_wh(d):
    if d.available_energy_wh is not None:
        return d.available_energy_wh
    s = d.spec
    return max(s.capacity_wh * s.health * d.battery_pct / 100 - s.capacity_wh * s.reserve_pct / 100, 0.0)

def max_radius_m(d):
    """Farthest launchpad distance the drone could reach and return from (transit only)."""
    wh_per_m = d.spec.cruise_power / d.spec.cruise_speed / 3600.0
    return min(usable_wh(d) / ((1 + d.spec.wind_margin) * 2 * wh_per_m), d.spec.max_range_m)

def need_wh(d, p):
    """Launch -> portion centroid -> sweep -> launch, incl. wind margin."""
    return (2 * leg_wh(d.spec, p.dist_m) + survey_wh(d.spec, p.area)) * (1 + d.spec.wind_margin)

def mission_min(d, p):
    s = d.spec
    return (2 * p.dist_m / s.cruise_speed + survey_path_m(s, p.area) / s.survey_speed) / 60.0

def feasible(d, p):
    """Energy fits AND farthest point is inside the launch-in/launch-out range limit."""
    return need_wh(d, p) <= usable_wh(d) and p.far_m <= d.spec.max_range_m

# ----------------------------------------------------------------------------------
# LaunchPad allocation: portion size decided by battery + trip distance
# ----------------------------------------------------------------------------------
def carve_by_capacity(drones, site_xy):
    """Returns ({drone_id: geometry}, uncovered_geometry) in launchpad-local metres."""
    cx, cy = site_xy.centroid.x, site_xy.centroid.y
    ang = math.degrees(math.atan2(cy, cx)) if math.hypot(cx, cy) > 1 else 0.0
    S = rotate(site_xy, -ang, origin=(0, 0))          # site now lies along +x: x = distance outward
    minx, miny, maxx, maxy = S.bounds
    remaining, t0, out = S, minx, {}

    for d in sorted(drones, key=lambda d: d.battery_pct):          # weakest first
        if remaining.is_empty or remaining.area < MIN_AREA_M2:
            break
        strip = lambda t: remaining.intersection(box(t0 - 1, miny - 1, t, maxy + 1)).buffer(0)
        if feasible(d, make_portion(remaining)):                   # can finish everything left
            out[d.id], remaining = remaining, Polygon()
            break
        lo, hi = t0, maxx                                          # binary search biggest feasible strip
        for _ in range(50):
            mid = (lo + hi) / 2
            g = strip(mid)
            if g.area > 0 and feasible(d, make_portion(g)): lo = mid
            else: hi = mid
        g = strip(lo)
        if g.area < MIN_AREA_M2:                                   # cannot do even a sliver -> grounded
            continue
        out[d.id] = g
        remaining, t0 = remaining.difference(g).buffer(0), lo

    back = lambda g: g if g.is_empty else rotate(g, ang, origin=(0, 0))
    return {k: back(v) for k, v in out.items()}, back(remaining)

# ----------------------------------------------------------------------------------
# Telemetry (battery fetch)
# ----------------------------------------------------------------------------------
def telemetry_http(url, retries=3):
    err = None
    for _ in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                data = json.load(r)
            levels = {}
            for record in data:
                did = str(record["id"])
                if did in levels:
                    raise ValueError(f"Duplicate drone ID: {did}")
                levels[did] = float(record["battery_pct"])
            return levels, []
        except Exception as e:
            err = e; time.sleep(1)
    sys.exit(f"Fleet API unreachable after {retries} tries: {err}")

def telemetry_mavlink(connections):
    try:
        from pymavlink import mavutil
    except ImportError:
        sys.exit("pymavlink not installed: pip install pymavlink")
    out, failed = {}, []
    for did, conn in connections.items():
        try:
            m = mavutil.mavlink_connection(conn)
            m.wait_heartbeat(timeout=5)
            msg = m.recv_match(type="SYS_STATUS", blocking=True, timeout=5)
            if msg is None or msg.battery_remaining < 0:
                raise RuntimeError("no battery estimate")
            out[did] = float(msg.battery_remaining)
            m.close()
        except Exception as e:
            failed.append((did, str(e)))
    return out, failed

# ----------------------------------------------------------------------------------
# Operator input
# ----------------------------------------------------------------------------------
def ask_float(msg, lo=None, hi=None, default=None):
    while True:
        raw = input(msg + (f" [{default}]" if default is not None else "") + ": ").strip()
        if raw == "" and default is not None: return default
        try: v = float(raw)
        except ValueError: print("  Enter a number."); continue
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            print(f"  Must be between {lo} and {hi}."); continue
        return v

def ask_latlon(msg, allow_blank=False):
    while True:
        raw = input(msg + ": ").strip()
        if allow_blank and raw == "": return None
        try:
            lat, lon = [float(x) for x in raw.replace(" ", "").split(",")]
            if -90 <= lat <= 90 and -180 <= lon <= 180: return (lat, lon)
        except ValueError:
            pass
        print("  Format: lat,lon  (e.g. 20.0123,78.4567)")

def prompt_spec(spec):
    print("\nDrone parameters (Enter = keep default)")
    for k, v in asdict(spec).items():
        setattr(spec, k, ask_float(f"  {k}", default=v))
    return spec

def get_site(cfg):
    if cfg.get("site"):
        pts = [tuple(p) for p in cfg["site"]]
    else:
        print("\nDisaster-site boundary: enter vertices as lat,lon (blank line to finish).")
        print("Give 2 points for a rectangle (opposite corners) or 3+ for a polygon.")
        pts = []
        while True:
            p = ask_latlon(f"  Vertex {len(pts)+1}", allow_blank=len(pts) >= 2)
            if p is None: break
            pts.append(p)
    if len(pts) == 2:
        (a, b), (c, d) = pts
        pts = [(a, b), (a, d), (c, d), (c, b)]
    if len(pts) < 3: sys.exit("Site needs at least 2 corners or 3 vertices.")
    return pts

def get_fleet(cfg, spec):
    t = cfg.get("telemetry")
    if not t:
        mode = ""
        while mode not in ("manual", "http", "mavlink", "battery_file"):
            mode = input("\nBattery source (manual / http / mavlink / battery_file): ").strip().lower()
        t = {"mode": mode}
        if mode == "http": t["url"] = input("Fleet API URL: ").strip()
        if mode == "battery_file": t["file"] = input("Battery JSON file path: ").strip()
        if mode == "mavlink":
            t["connections"] = {}
            while True:
                s = input("  Drone as ID=connection (e.g. D1=udp:127.0.0.1:14550), blank to finish: ").strip()
                if not s: break
                k, v = s.split("=", 1); t["connections"][k.strip()] = v.strip()
        if mode == "manual":
            t["drones"] = []
            n = int(ask_float("Number of drones", lo=1))
            for i in range(n):
                did = input(f"  Drone {i+1} ID [D{i+1}]: ").strip() or f"D{i+1}"
                t["drones"].append({"id": did, "battery_pct": ask_float("    Battery %", 0, 100)})
    failed, overrides = [], {}
    available_energy = {}
    temperatures = {}
    if t["mode"] == "manual":
        records = t["drones"]
    elif t["mode"] == "battery_file":
        with open(t["file"], "r") as f:
            data = json.load(f)
        records = data["drones"]
    else:
        levels, failed = (telemetry_http(t["url"]) if t["mode"] == "http"
                          else telemetry_mavlink(t["connections"]))
        records = [{"id": did, "battery_pct": pct} for did, pct in levels.items()]
    levels, seen_ids = {}, set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each telemetry record must be an object")
        if "id" not in record:
            raise ValueError("Telemetry record is missing drone id")
        did = str(record["id"])
        if did in seen_ids:
            raise ValueError(f"Duplicate drone ID: {did}")
        seen_ids.add(did)
        if "battery_pct" not in record:
            raise ValueError(f"Telemetry record for {did} is missing battery_pct")
        try:
            pct = float(record["battery_pct"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid battery percentage for {did}") from exc
        if not math.isfinite(pct) or not 0 <= pct <= 100:
            raise ValueError(f"Invalid battery percentage for {did}: {pct}")
        levels[did] = pct
        record_spec = record.get("spec", {})
        if record_spec is None:
            record_spec = {}
        if not isinstance(record_spec, dict):
            raise ValueError(f"Invalid spec for {did}")
        metadata = dict(record_spec)
        for field in ("capacity_wh", "health"):
            if field in record:
                metadata[field] = record[field]
        overrides[did] = metadata
        if "temperature_c" in record:
            temperatures[did] = record["temperature_c"]
        if "available_energy_wh" in record:
            try:
                available = float(record["available_energy_wh"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid available_energy_wh for {did}") from exc
            if not math.isfinite(available) or available < 0:
                raise ValueError(f"Invalid available_energy_wh for {did}: {available}")
            available_energy[did] = available
    drones = []
    for did, pct in levels.items():
        drone_spec = DroneSpec(**{**asdict(spec), **overrides.get(did, {})})
        drones.append(Drone(did, pct, drone_spec,
                            available_energy.get(did), temperatures.get(did)))
    if not drones: sys.exit("No drone with a valid battery reading - cannot plan.")
    return drones, failed

# ----------------------------------------------------------------------------------
# Main: plan, report, export
# ----------------------------------------------------------------------------------
def to_geojson_feature(geom, proj, props):
    polys = geom.geoms if hasattr(geom, "geoms") else [geom]
    rings = [[[proj.to_ll(x, y)[1], proj.to_ll(x, y)[0]] for x, y in q.exterior.coords]
             for q in polys if q.geom_type == "Polygon" and not q.is_empty]
    return {"type": "Feature", "properties": props,
            "geometry": {"type": "MultiPolygon", "coordinates": [[r] for r in rings]}}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()
    cfg = json.load(open(args.config)) if args.config else {}
    interactive = not args.config

    # --- operator input ---
    launch = tuple(cfg["launchpad"]) if cfg.get("launchpad") else ask_latlon("Launchpad position lat,lon")
    site_ll = get_site(cfg)
    spec = DroneSpec(**cfg.get("spec", {}))
    if interactive and input("\nEdit drone parameters? (y/N): ").strip().lower() == "y":
        spec = prompt_spec(spec)
    drones, failed = get_fleet(cfg, spec)

    proj = Projector(*launch)
    site_xy = Polygon([proj.to_xy(*p) for p in site_ll]).buffer(0)
    if site_xy.is_empty or site_xy.area <= 0:
        sys.exit("Site boundary is invalid (self-intersecting or zero area).")

    # --- allocate ---
    assigned, uncovered = carve_by_capacity(drones, site_xy)

    # --- report ---
    total = site_xy.area
    print(f"\nSite area {total/1e4:.1f} ha | {len(drones)} drones online")
    for did, why in failed: print(f"  ! {did} excluded: {why}")
    hdr = (f"{'Drone':<7}{'Batt%':>6}{'Usable Wh':>10}{'MaxRadius m':>12}{'Area ha':>9}{'% site':>8}"
           f"{'Dist m':>8}{'Far m':>7}{'Time min':>9}{'Need Wh':>9}{'Margin Wh':>10}  Status")
    print("\n" + hdr + "\n" + "-" * (len(hdr) + 12))
    rows = []
    covered_any = bool(assigned)
    for d in sorted(drones, key=lambda d: d.battery_pct):
        g = assigned.get(d.id)
        if g is not None:
            p = make_portion(g); e = need_wh(d, p)
            status = "ASSIGNED"
            vals = (p.area / 1e4, 100 * p.area / total, p.dist_m, p.far_m, mission_min(d, p), e, usable_wh(d) - e)
        else:
            status = "STANDBY (site fully covered)" if (uncovered.is_empty or uncovered.area < MIN_AREA_M2) \
                else "GROUNDED - battery/range too low"
            vals = (0, 0, 0, 0, 0, 0, usable_wh(d))
        print(f"{d.id:<7}{d.battery_pct:>6.0f}{usable_wh(d):>10.1f}{max_radius_m(d):>12.0f}"
              f"{vals[0]:>9.1f}{vals[1]:>8.1f}{vals[2]:>8.0f}{vals[3]:>7.0f}{vals[4]:>9.1f}{vals[5]:>9.1f}{vals[6]:>10.1f}  {status}")
        rows.append({"drone": d.id, "battery_pct": d.battery_pct, "usable_wh": round(usable_wh(d), 1),
                     "max_radius_m": round(max_radius_m(d)), "area_ha": round(vals[0], 2),
                     "pct_of_site": round(vals[1], 1), "dist_m": round(vals[2]), "far_m": round(vals[3]),
                     "mission_min": round(vals[4], 1), "energy_needed_wh": round(vals[5], 1),
                     "margin_wh": round(vals[6], 1), "status": status})
    unc_ha = 0.0 if uncovered.is_empty else uncovered.area / 1e4
    print(f"\nCovered {100*(total-(0 if uncovered.is_empty else uncovered.area))/total:.1f}% of the site.")
    if unc_ha * 1e4 >= MIN_AREA_M2:
        print(f"!! UNCOVERED: {unc_ha:.1f} ha ({100*unc_ha*1e4/total:.1f}%) - no available drone can reach/finish it. "
              f"Swap batteries on grounded drones or add drones.")

    # --- export ---
    os.makedirs(args.out_dir, exist_ok=True)
    feats = []
    for d in drones:
        if d.id in assigned:
            p = make_portion(assigned[d.id])
            feats.append(to_geojson_feature(assigned[d.id], proj, {
                "drone": d.id, "area_ha": round(p.area / 1e4, 2), "dist_from_launch_m": round(p.dist_m)}))
    if unc_ha * 1e4 >= MIN_AREA_M2:
        feats.append(to_geojson_feature(uncovered, proj, {"drone": None, "status": "UNCOVERED", "area_ha": round(unc_ha, 2)}))
    json.dump({"type": "FeatureCollection", "features": feats},
              open(os.path.join(args.out_dir, "mission_plan.geojson"), "w"), indent=1)
    json.dump({"launchpad": launch, "site_ha": round(total / 1e4, 2), "assignments": rows,
               "uncovered_ha": round(unc_ha, 2), "unreachable_drones": failed},
              open(os.path.join(args.out_dir, "mission_plan.json"), "w"), indent=1)
    print(f"\nSaved mission_plan.json and mission_plan.geojson in {os.path.abspath(args.out_dir)}")

if __name__ == "__main__":
    main()