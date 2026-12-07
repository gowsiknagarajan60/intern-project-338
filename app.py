"""Local Streamlit interface for testing Project 338 road sign images."""

from pathlib import Path

import streamlit as st

from src.inference import get_detector, image_to_png_bytes

ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "sample_images"

st.set_page_config(page_title="Project 338 | Reflectivity Check", page_icon="🚧", layout="wide")
st.title("Road sign reflectivity check")
st.write(
    "Run the trained Project 338 YOLOv9 model on a road sign image. "
    "Signs predicted as **non-reflective** are highlighted as high maintenance priority."
)

with st.sidebar:
    st.header("Prediction settings")
    confidence = st.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05)
    iou = st.slider("IoU threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)

sample_paths = sorted(
    path for path in SAMPLE_DIR.iterdir()
    if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)
choice = st.selectbox(
    "Choose a sample_images file (optional)",
    options=["None"] + [path.name for path in sample_paths],
)
uploaded = st.file_uploader("Or upload an image from your computer", type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"])

selected_path = next((path for path in sample_paths if path.name == choice), None)
image_bytes = uploaded.getvalue() if uploaded is not None else (selected_path.read_bytes() if selected_path else None)
image_name = uploaded.name if uploaded is not None else (selected_path.name if selected_path else None)

if image_bytes is None:
    st.info("Upload an image above or add images to the sample_images folder and rerun the app.")
else:
    try:
        with st.spinner("Loading model and running prediction…"):
            detector = get_detector()
            output = detector.predict(image_bytes, confidence=confidence, iou=iou)
        st.subheader(f"Results: {image_name}")
        left, right = st.columns(2)
        with left:
            st.image(image_bytes, caption="Original image", use_container_width=True)
        with right:
            st.image(output["annotated_image"], caption="Annotated detections", use_container_width=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Total signs detected", output["total_detections"])
        c2.metric("Reflective", output["counts"]["reflective"])
        c3.metric("Non-reflective · high priority", output["counts"]["non-reflective"])
        if output["counts"]["non-reflective"]:
            st.error(f"Maintenance review recommended: {output['counts']['non-reflective']} non-reflective sign(s) detected.")
        else:
            st.success("No non-reflective signs were detected at the selected confidence threshold.")

        st.subheader("Detection details")
        if output["detections"]:
            st.dataframe(
                [
                    {
                        "Class": item["class_name"],
                        "Confidence": f"{item['confidence']:.1%}",
                        "Bounding box (x1, y1, x2, y2)": tuple(item["bbox"].values()),
                        "Maintenance priority": item["maintenance_priority"],
                    }
                    for item in output["detections"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.write("No signs detected. Try lowering the confidence threshold.")
        st.download_button(
            "Download annotated image",
            data=image_to_png_bytes(output["annotated_image"]),
            file_name=f"{Path(image_name).stem}_annotated.png",
            mime="image/png",
        )
    except Exception as error:
        st.error(f"Could not run prediction: {error}")
        st.caption("Check that models/best.pt exists and that the uploaded file is a valid image.")
