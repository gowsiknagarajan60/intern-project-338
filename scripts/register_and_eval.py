import os
from pathlib import Path
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from ultralytics import YOLO

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "project_338_reflectivity")
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/best.pt")).resolve()
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "road_sign_reflectivity_yolo")


def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))

    try:
        client.create_registered_model(REGISTERED_MODEL_NAME)
    except MlflowException:
        pass  # Model already exists

    with mlflow.start_run(run_name="best_pt_baseline_registration") as run:
        mlflow.log_param("model_source", str(MODEL_PATH))
        mlflow.log_param("task", getattr(model, "task", "detect"))
        mlflow.log_param("classes", str(model.names))

        mlflow.log_metric("baseline_confidence_threshold", 0.25)
        mlflow.log_metric("model_size_mb", round(MODEL_PATH.stat().st_size / (1024 * 1024), 2))

        mlflow.log_artifact(str(MODEL_PATH), artifact_path="weights")

        artifact_file_uri = f"{run.info.artifact_uri.rstrip('/')}/weights/{MODEL_PATH.name}"
        mv = client.create_model_version(
            name=REGISTERED_MODEL_NAME,
            source=artifact_file_uri,
            run_id=run.info.run_id,
        )

        print(f"Run ID: {run.info.run_id}")
        print(f"Registered '{REGISTERED_MODEL_NAME}' version: {mv.version}")


if __name__ == "__main__":
    main()