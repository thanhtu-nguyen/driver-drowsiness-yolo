import time
from dataclasses import dataclass
from typing import Iterable

@dataclass
class DrowsinessState:
    closed_eye_started_at: float | None = None
    yawn_started_at: float | None = None
    status: str = "SAFE"
    reason: str = "No danger signal"

class DrowsinessLogic:
    """Temporal logic to avoid false alarms from a single noisy frame."""
    def __init__(self, closed_eye_seconds: float = 2.0, yawn_seconds: float = 1.5):
        self.closed_eye_seconds = closed_eye_seconds
        self.yawn_seconds = yawn_seconds
        self.state = DrowsinessState()

    @staticmethod
    def _contains_any(labels: Iterable[str], targets: Iterable[str]) -> bool:
        norm = {x.lower().replace(" ", "_") for x in labels}
        target_norm = {x.lower().replace(" ", "_") for x in targets}
        return bool(norm & target_norm)

    def update(self, labels: list[str], now: float | None = None,
               closed_eye_classes: tuple[str, ...] = ("closed_eye", "closed-eyes", "close"),
               yawn_classes: tuple[str, ...] = ("yawn", "yawning")) -> tuple[str, str, bool]:
        now = now or time.time()
        closed_eye = self._contains_any(labels, closed_eye_classes)
        yawn = self._contains_any(labels, yawn_classes)

        if closed_eye:
            if self.state.closed_eye_started_at is None:
                self.state.closed_eye_started_at = now
        else:
            self.state.closed_eye_started_at = None

        if yawn:
            if self.state.yawn_started_at is None:
                self.state.yawn_started_at = now
        else:
            self.state.yawn_started_at = None

        closed_eye_duration = 0.0 if self.state.closed_eye_started_at is None else now - self.state.closed_eye_started_at
        yawn_duration = 0.0 if self.state.yawn_started_at is None else now - self.state.yawn_started_at

        should_alarm = False
        if closed_eye_duration >= self.closed_eye_seconds:
            self.state.status = "DANGER"
            self.state.reason = f"Eyes closed for {closed_eye_duration:.1f}s"
            should_alarm = True
        elif yawn_duration >= self.yawn_seconds:
            self.state.status = "WARNING"
            self.state.reason = f"Yawning detected for {yawn_duration:.1f}s"
            should_alarm = True
        else:
            self.state.status = "SAFE"
            self.state.reason = "No persistent danger signal"

        return self.state.status, self.state.reason, should_alarm
