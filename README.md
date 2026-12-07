# Project 338: Road Sign Reflectivity Detection

Local Flask application for running the trained YOLOv9 road sign reflectivity model. Upload an image from your computer to detect `reflective` and `non-reflective` signs, review confidence and bounding boxes, and download annotated PNG, JSON, and CSV artifacts. Non-reflective detections include a maintenance alert.

## Open the correct folder in VS Code

The Git repository and application root is the inner `project_338_mlops` folder. Open that folder in VS Code (the folder containing `app`, `models`, `scripts`, and `run_web.ps1`). The outer workspace may also contain a `.venv`; the launcher prefers the project-local `.venv` and uses the outer one only as a fallback.

## Start the app on Windows

From the outer workspace in PowerShell:

```powershell
Set-Location .\project_338_mlops
.\run_web.ps1
```

If the terminal is already in the inner project folder, run:

```powershell
.\run_web.ps1
```

Open `http://localhost:8000`. To select another port or confidence threshold:

```powershell
.\run_web.ps1 -Port 8001 -Confidence 0.35
```

The launcher uses `models\best.pt`, checks the Python dependencies, and runs Flask. If dependencies need to be installed in the project environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
```

Select the inner `.venv\Scripts\python.exe` as the VS Code interpreter.

## Prediction files

Each successful upload saves files in `artifacts/`:

- `<run-id>_annotated.png`
- `<run-id>_detections.json`
- `<run-id>_detections.csv`

The results panel includes browser download links. Generated artifacts, virtual environments, MLflow runs and databases, and logs are ignored by Git.

## Evaluation context

The project targets precision of at least 85% and recall of at least 80%. The checkpoint metadata currently reports precision `0.80939` and recall `0.71984`; these are below those targets. Confidence scores from individual predictions are not precision or recall measurements. Re-evaluate on a representative validation dataset before treating the target as achieved.

## GitHub

The `main` branch publishes to `https://github.com/gowsiknagarajan60/intern-project-338.git`. The tracked `models/best.pt` is the inference checkpoint; local generated files remain untracked.
