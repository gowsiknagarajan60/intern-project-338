# Model weights

The local app loads `models/best.pt` by default. The Project 338 checkpoint supplied for this migration is stored there. If you clone the repository without that file, copy your trained `best.pt` into this folder and name it `best.pt`. You can change the path with the `YOLO_MODEL_PATH` environment variable.

Model files are large binary artifacts. Keep only the inference checkpoint needed by this app; do not commit training checkpoints, datasets, or run outputs. If GitHub rejects the checkpoint due to repository or file-size limits, keep it out of Git and follow the same copy instruction after cloning.
