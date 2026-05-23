from src.drowsiness_logic import DrowsinessLogic


def test_closed_eye_alarm_after_threshold():
    logic = DrowsinessLogic(closed_eye_seconds=2.0, yawn_seconds=1.5)
    status, reason, alarm = logic.update(["closed_eye"], now=100.0)
    assert status == "SAFE"
    assert alarm is False

    status, reason, alarm = logic.update(["closed_eye"], now=102.1)
    assert status == "DANGER"
    assert "Eyes closed" in reason
    assert alarm is True


def test_closed_eye_resets_when_open():
    logic = DrowsinessLogic(closed_eye_seconds=2.0, yawn_seconds=1.5)
    logic.update(["closed_eye"], now=100.0)
    status, reason, alarm = logic.update(["open_eye"], now=101.0)
    assert status == "SAFE"
    assert alarm is False


def test_yawn_warning_after_threshold():
    logic = DrowsinessLogic(closed_eye_seconds=2.0, yawn_seconds=1.5)
    logic.update(["yawn"], now=50.0)
    status, reason, alarm = logic.update(["yawn"], now=51.6)
    assert status == "WARNING"
    assert "Yawning" in reason
    assert alarm is True
