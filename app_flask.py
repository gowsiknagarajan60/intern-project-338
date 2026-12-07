"""Optional Flask upload form with an annotated image result."""

import base64

from flask import Flask, render_template_string, request

from src.inference import get_detector, image_to_png_bytes

app = Flask(__name__)
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Project 338 Reflectivity Check</title>
<style>body{font:16px sans-serif;max-width:950px;margin:2rem auto;padding:0 1rem}img{max-width:100%;height:auto}.priority{color:#a22;font-weight:bold}table{border-collapse:collapse}td,th{padding:.5rem;border:1px solid #ccc}</style></head>
<body><h1>Road sign reflectivity check</h1>
<form method="post" enctype="multipart/form-data"><label>Image <input type="file" name="image" accept="image/*" required></label>
<label>Confidence <input type="number" name="confidence" min="0" max="1" step="0.05" value="0.25"></label>
<label>IoU <input type="number" name="iou" min="0" max="1" step="0.05" value="0.50"></label>
<button type="submit">Analyze image</button></form>
{% if error %}<p role="alert">{{ error }}</p>{% endif %}
{% if result %}<h2>{{ filename }}</h2>
{% if result.counts['non-reflective'] %}<p class="priority">Maintenance review recommended: {{ result.counts['non-reflective'] }} non-reflective sign(s).</p>{% else %}<p>No non-reflective signs detected at this threshold.</p>{% endif %}
<p>Total: {{ result.total_detections }} | Reflective: {{ result.counts.reflective }} | Non-reflective: {{ result.counts['non-reflective'] }}</p>
<img alt="Annotated detections" src="data:image/png;base64,{{ image_data }}">
<table><thead><tr><th>Class</th><th>Confidence</th><th>Bounding box</th><th>Priority</th></tr></thead><tbody>
{% for item in result.detections %}<tr><td>{{ item.class_name }}</td><td>{{ '%.1f'|format(item.confidence * 100) }}%</td><td>{{ item.bbox }}</td><td>{{ item.maintenance_priority }}</td></tr>{% endfor %}
</tbody></table>{% endif %}</body></html>"""
app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    image_data = None
    filename = None
    error = None
    if request.method == "POST":
        upload = request.files.get("image")
        filename = upload.filename if upload else None
        try:
            if upload is None or not upload.filename:
                raise ValueError("Choose an image file to upload")
            confidence = float(request.form.get("confidence", "0.25"))
            iou = float(request.form.get("iou", "0.50"))
            result = get_detector().predict(upload.read(), confidence=confidence, iou=iou)
            image_data = base64.b64encode(image_to_png_bytes(result["annotated_image"])).decode("ascii")
        except (ValueError, FileNotFoundError) as exc:
            error = str(exc)
    return render_template_string(PAGE, result=result, image_data=image_data, filename=filename, error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
