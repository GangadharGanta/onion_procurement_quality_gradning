import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
OUT_DIR = BASE_DIR / "outputs"
TEST_DIR = BASE_DIR / "data" / "split" / "test"
IMG_SIZE = (224, 224)

MODEL_OPTIONS = {
    "MobileNetV2 (transfer learning)": MODEL_DIR / "mobilenetv2.keras",
    "Small CNN (baseline)": MODEL_DIR / "small_cnn.keras",
}

GRADE_INFO = {
    "Acceptable": {
        "color": "green",
        "icon": ":material/check_circle:",
        "guidance": "Visually sound with no obvious bruising, rot, or sprouting. Suitable for standard sorting.",
    },
    "Damaged": {
        "color": "red",
        "icon": ":material/report:",
        "guidance": "Visible physical damage, bruising, or rot cues detected. Separate from prime stock.",
    },
    "Sprouted": {
        "color": "orange",
        "icon": ":material/spa:",
        "guidance": "Visible shoot or sprout cues detected. Route for immediate use or secondary grading.",
    },
}


@st.cache_resource(max_entries=4)
def load_trained_model(model_path: str):
    """Load and cache a saved Keras model by path."""
    import tensorflow as tf

    return tf.keras.models.load_model(model_path)


@st.cache_data(ttl="5m", max_entries=20)
def load_json_file(path_str: str):
    """Load a JSON artifact if it exists."""
    path = Path(path_str)
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def list_sample_test_images() -> dict[str, Path]:
    """Collect held-out test images for quick one-click testing."""
    samples: dict[str, Path] = {}
    if not TEST_DIR.exists():
        return samples
    for cls_dir in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
        for img_path in sorted(p for p in cls_dir.iterdir() if p.is_file()):
            label = f"{cls_dir.name} ({img_path.name})"
            samples[label] = img_path
    return samples


def predict_image(model, image: Image.Image, class_names: list[str]) -> tuple[str, float, pd.DataFrame]:
    """Run RGB preprocessing and return predicted label, confidence, and probability table."""
    resized = image.resize(IMG_SIZE)
    array = np.asarray(resized, dtype=np.float32)
    probs = model.predict(np.expand_dims(array, axis=0), verbose=0)[0]
    idx = int(np.argmax(probs))
    prob_df = pd.DataFrame(
        {
            "Class": class_names,
            "Probability (%)": [round(float(p) * 100.0, 2) for p in probs],
        }
    ).sort_values("Probability (%)", ascending=False, ignore_index=True)
    return class_names[idx], float(probs[idx]), prob_df


st.set_page_config(
    page_title="Onion quality grading",
    page_icon=":material/eco:",
    layout="wide",
)

st.title("Onion quality grading")
st.caption(
    "Supervised image classification prototype predicting Acceptable, Damaged, or Sprouted onions."
)
st.warning(
    "Educational prototype only. Lighting, background, camera angle, and unseen onion varieties "
    "can affect predictions. Always confirm grading manually.",
    icon=":material/warning:",
)

available = {name: path for name, path in MODEL_OPTIONS.items() if path.exists()}
class_names_path = MODEL_DIR / "class_names.json"

if not available or not class_names_path.exists():
    st.error(
        "No trained model or class mapping found. Run `python split_dataset.py` and "
        "`python train_and_evaluate.py` first.",
        icon=":material/error:",
    )
    st.stop()

class_names = load_json_file(str(class_names_path))
comparison_data = load_json_file(str(OUT_DIR / "model_comparison.json"))
dataset_summary = load_json_file(str(OUT_DIR / "dataset_summary.json"))

with st.sidebar:
    st.header("Configuration")
    choice = st.selectbox("Trained model", list(available.keys()))
    st.caption(f"Loaded artifact: `{available[choice].name}`")

    if comparison_data:
        st.subheader("Model test scores")
        for row in comparison_data:
            st.metric(
                row["model"],
                f"{row['test_accuracy'] * 100:.1f}% acc",
                f"Macro F1: {row['macro_f1']:.3f}",
                border=True,
            )

    st.subheader("Class definitions")
    for label, meta in GRADE_INFO.items():
        st.markdown(f"**{label}** — {meta['guidance']}")

view = st.segmented_control(
    "Workspace view",
    ["Grade onion image", "Model evaluation", "Dataset & limitations"],
    default="Grade onion image",
    label_visibility="collapsed",
)
if view is None:
    view = "Grade onion image"

if view == "Grade onion image":
    input_mode = st.segmented_control(
        "Image source",
        ["Upload image", "Use held-out test sample"],
        default="Upload image",
    )
    if input_mode is None:
        input_mode = "Upload image"

    selected_image: Image.Image | None = None
    image_caption = ""

    if input_mode == "Upload image":
        uploaded = st.file_uploader(
            "Choose an onion image",
            type=["jpg", "jpeg", "png", "webp", "bmp", "avif"],
        )
        if uploaded is not None:
            try:
                with Image.open(uploaded) as raw_img:
                    selected_image = ImageOps.exif_transpose(raw_img).convert("RGB")
                image_caption = f"Uploaded: {uploaded.name}"
            except Exception as exc:
                st.error(f"Could not open image `{uploaded.name}`: {exc}", icon=":material/error:")
    else:
        samples = list_sample_test_images()
        if not samples:
            st.info("No held-out test images found in `data/split/test`.", icon=":material/info:")
        else:
            sample_label = st.selectbox("Select a held-out test image", list(samples.keys()))
            sample_path = samples[sample_label]
            with Image.open(sample_path) as raw_img:
                selected_image = ImageOps.exif_transpose(raw_img).convert("RGB")
            image_caption = f"Test sample: {sample_label}"

    if selected_image is not None:
        col_img, col_pred = st.columns([1, 1], vertical_alignment="top")
        with col_img:
            with st.container(border=True):
                st.subheader("Input image")
                st.image(selected_image, caption=image_caption, width="stretch")
                st.caption(f"Original resolution: {selected_image.width} x {selected_image.height} px")

        with col_pred:
            with st.container(border=True):
                st.subheader("Prediction results")
                try:
                    with st.spinner("Running inference..."):
                        model = load_trained_model(str(available[choice]))
                        predicted_label, confidence, prob_df = predict_image(
                            model, selected_image, class_names
                        )
                    meta = GRADE_INFO.get(
                        predicted_label,
                        {"color": "blue", "icon": ":material/label:", "guidance": ""},
                    )
                    st.badge(predicted_label, icon=meta["icon"], color=meta["color"])
                    st.metric("Model confidence", f"{confidence * 100:.1f}%", border=True)
                    if meta["guidance"]:
                        st.caption(meta["guidance"])
                    st.bar_chart(prob_df, x="Class", y="Probability (%)", y_label="Confidence (%)")
                    st.dataframe(prob_df, hide_index=True)
                    st.caption(
                        "Confidence is the model's softmax score, not a calibrated guarantee that the grade is correct."
                    )
                except Exception as exc:
                    st.error(f"Could not run prediction: {exc}", icon=":material/error:")
    else:
        st.info(
            "Upload an onion photograph or switch to **Use held-out test sample** to run a prediction.",
            icon=":material/upload_file:",
        )

elif view == "Model evaluation":
    if not comparison_data:
        st.info(
            "No evaluation artifacts found in `outputs/`. Run `python train_and_evaluate.py` first.",
            icon=":material/info:",
        )
    else:
        best_row = comparison_data[0]
        total_images = (
            sum(sum(cls_counts.values()) for cls_counts in dataset_summary.values())
            if dataset_summary
            else "N/A"
        )
        with st.container(horizontal=True):
            st.metric("Top model (macro-F1)", best_row["model"], border=True)
            st.metric("Best test accuracy", f"{best_row['test_accuracy'] * 100:.1f}%", border=True)
            st.metric("Best macro-F1", f"{best_row['macro_f1']:.3f}", border=True)
            st.metric("Held-out test images", str(best_row["test_images"]), border=True)
            st.metric("Total unique images", str(total_images), border=True)

        with st.container(border=True):
            st.subheader("Model comparison")
            comp_df = pd.DataFrame(comparison_data)
            st.dataframe(comp_df, hide_index=True)

        model_names = [row["model"] for row in comparison_data]
        inspected = st.segmented_control(
            "Inspect model diagnostics",
            model_names,
            default=model_names[0],
        )
        if inspected is None:
            inspected = model_names[0]

        report = load_json_file(str(OUT_DIR / f"{inspected}_classification_report.json"))
        if report:
            with st.container(border=True):
                st.subheader(f"Per-class test metrics ({inspected})")
                rows = []
                for label in class_names + ["macro avg", "weighted avg"]:
                    if label in report:
                        entry = report[label]
                        rows.append(
                            {
                                "Category": label,
                                "Precision": round(float(entry["precision"]), 4),
                                "Recall": round(float(entry["recall"]), 4),
                                "F1-score": round(float(entry["f1-score"]), 4),
                                "Support": int(entry["support"]),
                            }
                        )
                st.dataframe(pd.DataFrame(rows), hide_index=True)

        col_curve, col_cm = st.columns(2)
        curve_path = OUT_DIR / f"{inspected}_training_curve.png"
        cm_path = OUT_DIR / f"{inspected}_confusion_matrix.png"
        with col_curve:
            with st.container(border=True):
                st.subheader("Training curve")
                if curve_path.exists():
                    st.image(str(curve_path), width="stretch")
                else:
                    st.caption("Training curve plot not found.")
        with col_cm:
            with st.container(border=True):
                st.subheader("Confusion matrix")
                if cm_path.exists():
                    st.image(str(cm_path), width="stretch")
                else:
                    st.caption("Confusion matrix plot not found.")

        err_img = OUT_DIR / f"{inspected}_misclassified.png"
        err_txt = OUT_DIR / f"{inspected}_misclassified.txt"
        with st.container(border=True):
            st.subheader("Misclassified test images")
            if err_img.exists():
                st.image(str(err_img), width="stretch")
            elif err_txt.exists():
                st.success(err_txt.read_text(encoding="utf-8").strip(), icon=":material/check_circle:")
            else:
                st.caption("No misclassification log found.")

else:
    if dataset_summary:
        with st.container(border=True):
            st.subheader("Dataset split distribution")
            split_df = pd.DataFrame(dataset_summary).T.reset_index().rename(columns={"index": "Split"})
            split_df["Total"] = split_df[class_names].sum(axis=1)
            st.dataframe(split_df, hide_index=True)
            melted = split_df.melt(
                id_vars=["Split"],
                value_vars=class_names,
                var_name="Class",
                value_name="Images",
            )
            st.bar_chart(melted, x="Split", y="Images", color="Class")
    else:
        st.info("Dataset summary not generated yet. Run `python train_and_evaluate.py`.", icon=":material/info:")

    with st.container(border=True):
        st.subheader("Known limitations")
        st.markdown(
            "- Visual labels (`Acceptable`, `Damaged`, `Sprouted`) reflect surface appearance only, "
            "not internal rot, chemical safety, or shelf life.\n"
            "- Small sample counts yield noisy validation/test metrics; expand the dataset with diverse "
            "batches, lighting, and backgrounds before operational deployment.\n"
            "- Duplicate raw images are removed via SHA-256 hashing during splitting, but near-duplicate "
            "photos of the same physical onion should still be grouped manually."
        )
