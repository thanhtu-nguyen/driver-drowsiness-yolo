import os
import time
import threading
from pathlib import Path

try:
    from playsound import playsound
except Exception:  # pragma: no cover
    playsound = None

class AlarmManager:
    """Non-blocking alarm manager with cooldown.

    If alarm audio is missing or playback package fails, it falls back to terminal bell.
    """
    def __init__(self, alarm_path: str = "assets/alarm.wav", cooldown_seconds: float = 3.0):
        self.alarm_path = alarm_path
        self.cooldown_seconds = cooldown_seconds
        self.last_alarm_time = 0.0
        self._lock = threading.Lock()

    def can_play(self) -> bool:
        return (time.time() - self.last_alarm_time) >= self.cooldown_seconds

    def trigger(self) -> None:
        with self._lock:
            if not self.can_play():
                return
            self.last_alarm_time = time.time()

        thread = threading.Thread(target=self._play, daemon=True)
        thread.start()

    def _play(self) -> None:
        path = Path(self.alarm_path)
        if playsound is not None and path.exists():
            try:
                playsound(str(path))
                return
            except Exception:
                pass
        print("\aALARM: Driver drowsiness detected!", flush=True)
