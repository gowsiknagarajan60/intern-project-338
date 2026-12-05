import io
import json
import os
import time
from pathlib import Path
from flask import Flask, jsonify, render_template, request
from PIL import Image
from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
from ultralytics import YOLO

from lineage_emitter import MarquezLineageEmitter

app = Flask(__name__)

MODEL_PATH = os.getenv("MODEL_PATH", "/app/models/best.pt")
MARQUEZ_URL = os.getenv("MARQUEZ_URL", "http://marquez:5000")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.25"))

# Prometheus metrics
REQUEST_COUNT = Counter(
    "road_sign_inference_requests_total",
    "Total inference requests received",
    ["endpoint", "status"],
)
INFERENCE_LATENCY = Histogram(
    "road_sign_inference_duration_seconds",
    "Time spent running YOLO inference",
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
DETECTIONS_TOTAL = Counter(
    "road_sign_detections_total",
    "Total detected road signs by class",
    ["class_name"],
)
LAST_AVG_CONFIDENCE = Gauge(
    "road_sign_last_avg_confidence",
    "Average detection confidence from the latest request",
)

# Load YOLO model once at startup
model = YOLO(MODEL_PATH)
lineage = MarquezLineageEmitter(marquez_url=MARQUEZ_URL, namespace="project_338")
EVALUATION_METRICS_PATH = Path(__file__).with_name("evaluation_metrics.json")


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model_path": MODEL_PATH,
        "classes": model.names,
    }), 200


@app.route("/metrics", methods=["GET"])
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


@app.route("/api/evaluation", methods=["GET"])
def evaluation_metrics():
    try:
        with EVALUATION_METRICS_PATH.open(encoding="utf-8") as metrics_file:
            payload = json.load(metrics_file)
        return jsonify(payload), 200
    except (OSError, json.JSONDecodeError) as exc:
        app.logger.error("Could not load evaluation metrics: %s", exc)
        return jsonify({
            "status": "not_evaluated",
            "source": "app/evaluation_metrics.json",
            "metrics": [
                {"key": "map50", "label": "mAP50", "value": None, "status": "Not evaluated"},
                {"key": "map50_95", "label": "mAP50-95", "value": None, "status": "Not evaluated"},
                {"key": "precision", "label": "Precision", "value": None, "status": "Not evaluated"},
                {"key": "recall", "label": "Recall", "value": None, "status": "Not evaluated"},
                {"key": "map45_90", "label": "mAP45-90", "value": None, "status": "Not reported"},
                {"key": "accuracy", "label": "Accuracy", "value": None, "status": "Not measured"},
            ],
        }), 200


@app.route("/alerts", methods=["POST"])
def alerts():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("alerts"), list):
        return jsonify({"error": "Expected an Alertmanager webhook payload with an alerts array"}), 400

    alert_items = payload["alerts"]
    app.logger.warning(
        "Alertmanager notification: status=%s alert_count=%d names=%s",
        payload.get("status", "unknown"),
        len(alert_items),
        [item.get("labels", {}).get("alertname", "unknown") for item in alert_items if isinstance(item, dict)],
    )
    return jsonify({"status": "accepted", "alert_count": len(alert_items)}), 200


@app.route("/predict", methods=["POST"])
def predict():
    run_id = lineage.new_run_id()
    filename = "uploaded_frame.jpg"

    if "file" not in request.files:
        REQUEST_COUNT.labels(endpoint="/predict", status="400").inc()
        return jsonify({"error": "No image file provided under form field 'file'"}), 400

    file = request.files["file"]
    filename = file.filename or filename

    lineage.emit_inference_event(
        job_name="road_sign_reflectivity_inference",
        run_id=run_id,
        event_type="START",
        input_name=f"input_image://{filename}",
        output_name="output_detections://reflectivity_predictions",
        model_version=os.path.basename(MODEL_PATH),
    )

    start_time = time.perf_counter()
    try:
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        with INFERENCE_LATENCY.time():
            results = model.predict(source=image, conf=CONF_THRESHOLD, verbose=False)

        detections = []
        confidences = []

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                cls_name = model.names.get(cls_id, str(cls_id))
                conf = float(box.conf[0].item())
                xyxy = [round(float(x), 2) for x in box.xyxy[0].tolist()]

                DETECTIONS_TOTAL.labels(class_name=cls_name).inc()
                confidences.append(conf)
                detections.append({
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": round(conf, 4),
                    "bbox_xyxy": xyxy,
                })

        if confidences:
            LAST_AVG_CONFIDENCE.set(sum(confidences) / len(confidences))
        else:
            LAST_AVG_CONFIDENCE.set(0.0)

        elapsed = round(time.perf_counter() - start_time, 4)
        REQUEST_COUNT.labels(endpoint="/predict", status="200").inc()

        lineage.emit_inference_event(
            job_name="road_sign_reflectivity_inference",
            run_id=run_id,
            event_type="COMPLETE",
            input_name=f"input_image://{filename}",
            output_name="output_detections://reflectivity_predictions",
            model_version=os.path.basename(MODEL_PATH),
        )

        return jsonify({
            "run_id": run_id,
            "inference_time_sec": elapsed,
            "num_detections": len(detections),
            "detections": detections,
        }), 200

    except Exception as exc:
        REQUEST_COUNT.labels(endpoint="/predict", status="500").inc()
        lineage.emit_inference_event(
            job_name="road_sign_reflectivity_inference",
            run_id=run_id,
            event_type="FAIL",
            input_name=f"input_image://{filename}",
            output_name="output_detections://reflectivity_predictions",
            model_version=os.path.basename(MODEL_PATH),
        )
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
