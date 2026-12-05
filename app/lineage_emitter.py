import os
import uuid
from datetime import datetime, timezone
import requests


class MarquezLineageEmitter:
    def __init__(self, marquez_url: str, namespace: str = "project_338"):
        self.marquez_url = marquez_url.rstrip("/")
        self.namespace = namespace

    def emit_inference_event(
        self,
        job_name: str,
        run_id: str,
        event_type: str,
        input_name: str,
        output_name: str,
        model_version: str = "best.pt",
    ):
        payload = {
            "eventType": event_type,  # START, COMPLETE, FAIL
            "eventTime": datetime.now(timezone.utc).isoformat(),
            "run": {
                "runId": run_id,
                "facets": {
                    "modelInfo": {
                        "_producer": "project_338_flask",
                        "_schemaURL": "https://openlineage.io/spec/facets/1-0-0/BaseFacet.json",
                        "weightsFile": model_version,
                    }
                },
            },
            "job": {
                "namespace": self.namespace,
                "name": job_name,
            },
            "inputs": [
                {
                    "namespace": self.namespace,
                    "name": input_name,
                }
            ],
            "outputs": [
                {
                    "namespace": self.namespace,
                    "name": output_name,
                }
            ],
            "producer": "https://github.com/project_338/flask-mlops",
        }

        try:
            resp = requests.post(
                f"{self.marquez_url}/api/v1/lineage",
                json=payload,
                timeout=3,
            )
            resp.raise_for_status()
        except Exception as exc:
            # Do not crash Flask inference if Marquez is temporarily unreachable
            print(f"[Lineage Warning] Failed to emit {event_type} event: {exc}")

    @staticmethod
    def new_run_id() -> str:
        return str(uuid.uuid4())