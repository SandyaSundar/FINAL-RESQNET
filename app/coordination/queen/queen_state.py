"""Leadership state and election epochs."""

from dataclasses import dataclass, field


@dataclass
class QueenState:
    queen_id: str | None = None
    leadership_epoch: int = 0
    election_in_progress: bool = False
    controller_connected: bool = True
    hybrid_mode: bool = False
    failed_queens: set[str] = field(default_factory=set)
    election_id: str | None = None
    agreed_voters: set[str] = field(default_factory=set)

    def begin_election(self, election_id: str) -> bool:
        if not election_id:
            raise ValueError("election_id is required")
        if self.election_in_progress:
            return False
        self.election_in_progress = True
        self.election_id = election_id
        self.agreed_voters.clear()
        return True

    def appoint(self, queen_id: str, voters: set[str]) -> None:
        if not queen_id:
            raise ValueError("Cannot appoint an empty queen id")
        self.leadership_epoch += 1
        self.queen_id = queen_id
        self.agreed_voters = set(voters)
        self.election_in_progress = False
        self.election_id = None
        self.hybrid_mode = True

    def clear_queen(self) -> None:
        self.queen_id = None
        self.agreed_voters.clear()
