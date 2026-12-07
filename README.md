# Project 338: Road Sign Reflectivity Detection

Project 338 uses a trained YOLOv9s detector to classify road signs as `reflective` or `non-reflective`. The local Streamlit app lets you inspect new images, see bounding boxes and confidence scores, and flag predicted non-reflective signs for maintenance review.

## Problem and objective

Weathering, UV exposure, dust, and material degradation can reduce a road sign's reflectivity. Signs that are harder to see under headlights can increase risk, while manual inspections take time and can vary between inspectors. The project objective is to detect reflective and non-reflective signs from ordinary images under varied lighting, supporting proactive inspection without specialized reflectivity equipment.

## Success criteria

The project targets at least 85% precision and 80% recall. It also sets aspirational operational goals of 20–30% fewer visibility-related accidents and 15–25% less inspection time or cost per kilometre. These operational outcomes require a real-world evaluation and are not established by this local inference application. Detector confidence is not the same as measured precision or recall.

## Model and dataset background

The supplied checkpoint was trained with YOLOv9s on Roboflow `gowsiks-workspace/project_338`, version 2. The Colab training workflow removed stray `project-338` labels and converted polygon labels to bounding boxes before training. This repository contains the supplied `best (2).pt` checkpoint renamed to `models/best.pt`; inference uses that trained checkpoint and does not download the dataset. The original Colab script has a Roboflow API key embedded in it; it is intentionally not copied into this repository. Rotate that key in Roboflow and use environment variables or Streamlit secrets for any future API credentials.

## Project layout

```text
.
├── app.py
├── models/
│   ├── best.pt
│   └── README.md
├── sample_images/
├── scripts/
│   └── test_local_image.py
├── src/
│   └── inference.py
├── requirements.txt
└── README.md
```

## Setup on Windows PowerShell

Use Python 3.11 or 3.12. From the repository root:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation for this terminal, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and activate again. Select `.venv` as the Python interpreter in VS Code (`Ctrl+Shift+P` → `Python: Select Interpreter`).

The requirements install Ultralytics and PyTorch. CPU inference works automatically. For an NVIDIA GPU, install the PyTorch build matching your CUDA/driver setup using the selector at [PyTorch Get Started](https://pytorch.org/get-started/locally/), then verify that PyTorch sees the GPU with `python -c "import torch; print(torch.cuda.is_available())"`. If needed, install that selected PyTorch build after the requirements file.

## Test one image from the terminal

Put an image in `sample_images` or use any local image path:

```powershell
python .\scripts\test_local_image.py .\sample_images\road-sign.jpg --conf 0.25 --iou 0.50
```

The script prints class, confidence, pixel bounding box, and maintenance priority for every detection. It writes `<image>_annotated.png` beside the source image. You can customize it:

```powershell
python .\scripts\test_local_image.py "C:\path\to\sign.jpg" --conf 0.35 --output .\outputs\sign-result.png
```

## Launch the local web app

```powershell
python -m streamlit run .\app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. Open it in a browser, upload an image from your PC or place one under `sample_images` and select it, adjust confidence and IoU, review detections, and download the annotated PNG. The first prediction loads the checkpoint and may take longer.

The checkpoint path defaults to `models/best.pt`. To use another local checkpoint in the current PowerShell session:

```powershell
$env:YOLO_MODEL_PATH = "C:\path\to\best.pt"
python -m streamlit run .\app.py
```

## Framework alternatives

The included interface uses Streamlit. To use FastAPI, retain `src/inference.py`, add `fastapi` and `uvicorn[standard]` to requirements, expose a `POST /predict` endpoint accepting an `UploadFile`, call `get_detector().predict(await file.read(), confidence=..., iou=...)`, and return the detection fields plus a base64 PNG or separate image response. FastAPI provides an interactive endpoint page at `/docs`. For Flask, add `flask`, create a Jinja2 form with an image upload and confidence input, call the same `predict` method on the uploaded bytes, and render its returned detections and annotated image. The inference module is independent of Streamlit so it can be reused by either framework.

## Git workflow

This workspace began without a `.git` directory. After reviewing files, use the commands below from the project root. The remote may already contain a README or initial commit; fetch it and rebase before pushing rather than force-pushing.

```powershell
git init
git branch -M main
git add .
git status --short
git commit -m "Build local Project 338 reflectivity detector"
git remote add origin https://github.com/gowsiknagarajan60/intern-project-338.git
git fetch origin
```

If `git fetch origin` succeeds and `origin/main` exists, incorporate those remote commits:

```powershell
git rebase origin/main
```

Resolve any reported conflicts (for example in README.md), run `git add <resolved-file>` and `git rebase --continue`, then push:

```powershell
git push -u origin main
```

If `origin` already exists, use `git remote set-url origin https://github.com/gowsiknagarajan60/intern-project-338.git` instead of `git remote add`. If the remote has no commits, the rebase reports there is no `origin/main`; skip the rebase and push. Do not use `--force` to overwrite remote history. Review `git status` and `git log --oneline --decorate -5` after pushing.
