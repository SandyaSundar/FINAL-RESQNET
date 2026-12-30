import math
import unittest

from .candidate_scoring import score_candidate
from .config import AlgorithmConfig
from .drone import DroneState
from .queen_election import QueenElection
from .queen_selection import select_queen
from .queen_state import QueenState
from .queen_succession import QueenSuccession


def drone(
    drone_id: str,
    battery: float = 80.0,
    distance: float = 10.0,
    workload: int = 1,
    heartbeat: int = 0,
) -> DroneState:
    return DroneState(
        drone_id,
        battery,
        (0.0, 0.0),
        distance,
        workload,
        last_heartbeat=heartbeat,
    )


class QueenAlgorithmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AlgorithmConfig()

    def test_weighted_score_and_deterministic_tie(self) -> None:
        candidate = drone("D1", battery=80.0, distance=10.0, workload=2)
        score = score_candidate(candidate, self.config)
        self.assertAlmostEqual(score.total_score, 0.45 * 0.8 + 0.30 * 0.9 + 0.25 * 0.8)
        winner, _ = select_queen([drone("D2"), drone("D1")], self.config)
        self.assertEqual(winner.drone_id, "D1")

    def test_ineligible_drones_are_excluded(self) -> None:
        low = drone("low", battery=24.9)
        disconnected = drone("disconnected")
        disconnected.can_communicate = False
        unhealthy = drone("unhealthy")
        unhealthy.flight_controller_healthy = False
        winner, ranked = select_queen([low, disconnected, unhealthy], self.config)
        self.assertIsNone(winner)
        self.assertEqual(ranked, [])

    def test_invalid_numeric_values_are_rejected(self) -> None:
        for kwargs in (
            {"battery": -1},
            {"battery": math.inf},
            {"distance": -1},
            {"distance": math.nan},
            {"workload": -1},
        ):
            with self.assertRaises(ValueError):
                drone("invalid", **kwargs)

    def test_controller_disconnect_and_election(self) -> None:
        state = QueenState()
        election = QueenElection(self.config, state)
        candidates = [drone("D1", battery=70), drone("D2", battery=90)]
        self.assertEqual(election.elect(candidates).status, "controller-connected")
        election.controller_disconnected()
        result = election.elect(candidates, election_id="e1", current_step=5)
        self.assertEqual((result.status, result.queen_id, result.epoch), ("elected", "D2", 1))
        self.assertTrue(state.hybrid_mode)
        self.assertIsNone(state.election_id)
        self.assertEqual(next(d for d in candidates if d.is_queen).last_heartbeat, 5)

    def test_duplicate_and_concurrent_elections_are_safe(self) -> None:
        election = QueenElection(self.config)
        election.controller_disconnected()
        drones = [drone("D1")]
        election.state.begin_election("active")
        self.assertEqual(election.elect(drones, election_id="other").status, "already-in-progress")
        election.state.election_in_progress = False
        self.assertEqual(election.elect(drones, election_id="active").status, "elected")
        self.assertEqual(election.elect(drones, election_id="active").status, "duplicate-ignored")

    def test_healthy_queen_is_not_replaced(self) -> None:
        election = QueenElection(self.config)
        election.controller_disconnected()
        drones = [drone("D1"), drone("D2", battery=100)]
        self.assertEqual(election.elect(drones, election_id="first").queen_id, "D2")
        result = election.elect(drones, election_id="second")
        self.assertEqual(result.status, "queen-healthy")
        self.assertEqual(election.state.leadership_epoch, 1)

    def test_succession_excludes_failed_queen_and_initializes_heartbeat(self) -> None:
        election = QueenElection(self.config)
        election.controller_disconnected()
        drones = [drone("D1", battery=100), drone("D2", battery=90)]
        election.elect(drones, election_id="first", current_step=1)
        queen = next(d for d in drones if d.is_queen)
        queen.operational = False
        result = QueenSuccession(election).succeed(drones, current_step=10)
        self.assertEqual(result.status, "elected")
        self.assertNotEqual(result.queen_id, queen.drone_id)
        self.assertIn(queen.drone_id, election.state.failed_queens)
        replacement = next(d for d in drones if d.is_queen)
        self.assertEqual(replacement.last_heartbeat, 10)

    def test_no_replacement_clears_queen(self) -> None:
        election = QueenElection(self.config)
        election.controller_disconnected()
        drones = [drone("D1")]
        election.elect(drones, election_id="first")
        drones[0].operational = False
        result = QueenSuccession(election).succeed(drones, current_step=4)
        self.assertEqual(result.status, "no-eligible-candidate")
        self.assertIsNone(election.state.queen_id)
        self.assertIsNone(election.state.election_id)
        self.assertFalse(drones[0].is_queen)

    def test_heartbeat_timeout_and_controller_protection(self) -> None:
        election = QueenElection(self.config)
        drones = [drone("D1", heartbeat=2)]
        self.assertEqual(
            QueenSuccession(election).succeed(drones, current_step=10).status,
            "controller-connected",
        )
        election.controller_disconnected()
        election.elect(drones, election_id="first", current_step=2)
        self.assertTrue(QueenSuccession(election).detect_failure(drones[0], 5))


if __name__ == "__main__":
    unittest.main()
