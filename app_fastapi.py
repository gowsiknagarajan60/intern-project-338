"""Optional FastAPI upload endpoint. Interactive UI: http://127.0.0.1:8000/docs"""

import base64

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from src.inference import get_detector, image_to_png_bytes

app = FastAPI(title="Project 338 Road Sign Reflectivity API")


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    confidence: float = Form(0.25),
    iou: float = Form(0.50),
) -> dict:
    """Run inference; response includes detections and a base64 PNG preview."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image file")
    try:
        result = get_detector().predict(await file.read(), confidence=confidence, iou=iou)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {
        "filename": file.filename,
        "detections": result["detections"],
        "counts": result["counts"],
        "total_detections": result["total_detections"],
        "maintenance_review_recommended": result["counts"]["non-reflective"] > 0,
        "annotated_png_base64": base64.b64encode(image_to_png_bytes(result["annotated_image"])).decode("ascii"),
    }
