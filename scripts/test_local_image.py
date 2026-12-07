"""Run a prediction for one local image and save its annotated copy."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import get_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a local image")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold, 0 to 1 (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.50, help="NMS IoU threshold, 0 to 1 (default: 0.50)")
    parser.add_argument("--output", type=Path, help="Output PNG path (default: <image>_annotated.png)")
    parser.add_argument("--model", type=Path, help="Model checkpoint path (default: models/best.pt)")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"image does not exist: {args.image}")

    detector = get_detector(str(args.model.resolve()) if args.model else None)
    result = detector.predict(args.image, confidence=args.conf, iou=args.iou)
    output_path = args.output or args.image.with_name(f"{args.image.stem}_annotated.png")
    result["annotated_image"].save(output_path)

    print(f"Image size: {result['image_size']['width']} x {result['image_size']['height']}")
    print(f"Detections: {result['total_detections']}")
    print(f"Reflective: {result['counts']['reflective']}")
    print(f"Non-reflective: {result['counts']['non-reflective']}")
    for item in result["detections"]:
        box = item["bbox"]
        print(
            f"{item['class_name']} conf={item['confidence']:.3f} "
            f"box=({box['x1']}, {box['y1']}, {box['x2']}, {box['y2']}) "
            f"priority={item['maintenance_priority']}"
        )
    print(f"Annotated image saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
