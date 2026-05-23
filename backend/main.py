from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import cv2
import numpy as np
from pydantic import BaseModel
from typing import List

from src.detector import YOLODrowsinessDetector
from backend.logger import get_logger

logger = get_logger("fastapi_backend")

app = FastAPI(title="DrowsGuard API", description="Driver Drowsiness Detection API", version="1.0.0")

# Initialize detector globally
detector = None

@app.on_event("startup")
def startup_event():
    global detector
    try:
        # Defaults to best.pt or yolov8n.pt
        logger.info("Loading YOLO model...")
        import os
        model_path = "runs/detect/drowsiness_yolo/weights/best.pt"
        if not os.path.exists(model_path):
            model_path = "yolov8n.pt" # Fallback
            logger.warning(f"best.pt not found, falling back to {model_path}")
        
        detector = YOLODrowsinessDetector(model_path=model_path, conf=0.35, iou=0.45)
        logger.info("YOLO model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")

class Box(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int

class DetectionResult(BaseModel):
    label: str
    confidence: float
    box: Box

@app.post("/api/v1/detect", response_model=List[DetectionResult])
async def detect(file: UploadFile = File(...)):
    if not detector:
        raise HTTPException(status_code=500, detail="Model not loaded")
        
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
            
        detections, _ = detector.predict(frame)
        
        result = []
        for det in detections:
            result.append(
                DetectionResult(
                    label=det.label,
                    confidence=float(det.confidence),
                    box=Box(x1=int(det.box[0]), y1=int(det.box[1]), x2=int(det.box[2]), y2=int(det.box[3]))
                )
            )
        return result
        
    except Exception as e:
        logger.error(f"Error during detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
