"""Reusable inference helpers for the Project 338 road sign model."""

from __future__ import annotations

import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"


def _class_names(model: YOLO) -> dict[int, str]:
    names: Any = model.names
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    return {index: str(value) for index, value in enumerate(names)}


def _canonical_class(name: str) -> str | None:
    """Map common spelling variants onto the two project class labels."""
    key = "".join(character for character in name.casefold() if character.isalnum())
    if key == "reflective":
        return "reflective"
    if key in {"nonreflective", "notreflective", "nonreflectivesign"}:
        return "non-reflective"
    return None


class RoadSignDetector:
    """Load a YOLO checkpoint and return structured detections and a preview."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        configured_path = model_path or os.environ.get("YOLO_MODEL_PATH") or DEFAULT_MODEL_PATH
        self.model_path = Path(configured_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model weights were not found at {self.model_path}. "
                "Copy your trained checkpoint to models/best.pt or set YOLO_MODEL_PATH."
            )
        self.model = YOLO(str(self.model_path))
        self.names = _class_names(self.model)

    def predict(
        self,
        image: str | Path | bytes | bytearray | Image.Image,
        confidence: float = 0.25,
        iou: float = 0.50,
    ) -> dict[str, Any]:
        """Predict on a path, encoded image bytes, or PIL image.

        Coordinates are pixel values in the original image, in xyxy order.
        The annotated result is returned as an RGB PIL image.
        """
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not 0.0 <= iou <= 1.0:
            raise ValueError("iou must be between 0 and 1")

        source: Any = image
        if isinstance(image, (bytes, bytearray)):
            decoded = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
            if decoded is None:
                raise ValueError("The supplied bytes are not a readable image")
            source = decoded
        elif isinstance(image, Image.Image):
            source = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        elif isinstance(image, (str, Path)) and not Path(image).is_file():
            raise FileNotFoundError(f"Image not found: {image}")

        result = self.model.predict(
            source=source,
            conf=confidence,
            iou=iou,
            device=None,  # Ultralytics selects CUDA when available, otherwise CPU.
            verbose=False,
        )[0]

        counts = {"reflective": 0, "non-reflective": 0}
        detections: list[dict[str, Any]] = []
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = self.names.get(class_id, str(class_id))
            score = float(box.conf.item())
            x1, y1, x2, y2 = (int(round(value)) for value in box.xyxy[0].tolist())
            canonical = _canonical_class(class_name)
            if canonical is not None:
                counts[canonical] += 1
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": score,
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "maintenance_priority": "High" if canonical == "non-reflective" else "Routine",
                }
            )

        annotated_bgr = result.plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        return {
            "detections": detections,
            "counts": counts,
            "total_detections": len(detections),
            "annotated_image": Image.fromarray(annotated_rgb),
            "image_size": {"width": int(result.orig_shape[1]), "height": int(result.orig_shape[0])},
        }


@lru_cache(maxsize=2)
def get_detector(model_path: str | None = None) -> RoadSignDetector:
    """Cache loaded checkpoints when used by the Streamlit app."""
    return RoadSignDetector(model_path)


def image_to_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
