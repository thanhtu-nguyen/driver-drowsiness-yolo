from dataclasses import dataclass

@dataclass
class DrowsinessConfig:
    model_path: str = "runs/detect/drowsiness_yolo/weights/best.pt"
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    imgsz: int = 640
    closed_eye_seconds: float = 2.0
    yawn_seconds: float = 1.5
    alarm_cooldown_seconds: float = 3.0
    danger_classes: tuple[str, ...] = ("closed_eye", "closed-eyes", "close", "yawn", "yawning", "drowsy")
    closed_eye_classes: tuple[str, ...] = ("closed_eye", "closed-eyes", "close", "eyeclosed", "closed eye")
    yawn_classes: tuple[str, ...] = ("yawn", "yawning")
