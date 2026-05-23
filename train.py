import argparse
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO for driver drowsiness detection")
    parser.add_argument("--data", default="configs/data.yaml", help="YOLO data.yaml path")
    parser.add_argument("--model", default="yolov8n.pt", help="Base YOLO model, e.g. yolov8n.pt/yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", default="drowsiness_yolo")
    return parser.parse_args()


def main():
    args = parse_args()
    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, name=args.name)
    model.val(data=args.data, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
