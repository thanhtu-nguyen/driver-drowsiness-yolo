import argparse
import cv2

from src.alarm import AlarmManager
from src.config import DrowsinessConfig
from src.detector import YOLODrowsinessDetector
from src.drowsiness_logic import DrowsinessLogic


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time driver drowsiness detection")
    parser.add_argument("--model", default=DrowsinessConfig.model_path)
    parser.add_argument("--source", default="0", help="0 for webcam or path to video")
    parser.add_argument("--alarm", default="assets/alarm.wav")
    parser.add_argument("--conf", type=float, default=DrowsinessConfig.conf_threshold)
    parser.add_argument("--closed-eye-seconds", type=float, default=DrowsinessConfig.closed_eye_seconds)
    parser.add_argument("--yawn-seconds", type=float, default=DrowsinessConfig.yawn_seconds)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = DrowsinessConfig(conf_threshold=args.conf,
                           closed_eye_seconds=args.closed_eye_seconds,
                           yawn_seconds=args.yawn_seconds)
    detector = YOLODrowsinessDetector(args.model, conf=cfg.conf_threshold, iou=cfg.iou_threshold, imgsz=cfg.imgsz)
    logic = DrowsinessLogic(cfg.closed_eye_seconds, cfg.yawn_seconds)
    alarm = AlarmManager(args.alarm, cfg.alarm_cooldown_seconds)

    source = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    show_window = True  # trạng thái hiển thị cửa sổ

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        detections, _ = detector.predict(frame)
        labels = [d.label for d in detections]
        status, reason, should_alarm = logic.update(labels,
                                                    closed_eye_classes=cfg.closed_eye_classes,
                                                    yawn_classes=cfg.yawn_classes)
        if should_alarm:
            alarm.trigger()

        output = detector.draw(frame, detections, status, reason)

        if show_window:
            cv2.imshow("Driver Drowsiness Detection", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):  # thoát chương trình
            break
        elif key == ord("h"):  # toggle hiển thị
            if show_window:
                cv2.destroyWindow("Driver Drowsiness Detection")
            show_window = not show_window

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
