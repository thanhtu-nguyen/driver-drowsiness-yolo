from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]

class YOLODrowsinessDetector:
    def __init__(self, model_path: str, conf: float = 0.35, iou: float = 0.45, imgsz: int = 640):
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. Train first or pass --model path/to/best.pt"
            )
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.names = self.model.names

    def predict(self, frame: np.ndarray) -> tuple[list[Detection], Any]:
        results = self.model.predict(frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz, verbose=False)
        result = results[0]
        detections: list[Detection] = []
        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
                label = str(self.names.get(cls_id, cls_id))
                detections.append(Detection(label=label, confidence=conf, box=(x1, y1, x2, y2)))
        return detections, result

    @staticmethod
    def draw(frame: np.ndarray, detections: list[Detection], status: str, reason: str) -> np.ndarray:
        output = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.box
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(output, f"{det.label} {det.confidence:.2f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        color = (0, 0, 255) if status == "DANGER" else (0, 165, 255) if status == "WARNING" else (0, 255, 0)
        cv2.rectangle(output, (0, 0), (output.shape[1], 70), color, -1)
        cv2.putText(output, f"{status}: {reason}", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        return output
