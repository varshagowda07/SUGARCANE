import io
import json
import base64
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

st.set_page_config(
    page_title="Sugarcane Leaf Disease AI",
    page_icon="🌿",
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
ART = ROOT / "sugarcane_complete_project"
META_PATH = ART / "experiment_metadata.json"
LABEL_PATH = ART / "labels.json"

# Load only small metadata at startup. TensorFlow is deliberately imported only
# when a user requests a prediction, so the dashboard can render immediately.
@st.cache_data
def load_metadata():
    if not META_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found: {META_PATH}")
    if not LABEL_PATH.exists():
        raise FileNotFoundError(f"Labels file not found: {LABEL_PATH}")

    with META_PATH.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    with LABEL_PATH.open("r", encoding="utf-8") as f:
        labels = json.load(f)

    if not isinstance(meta, dict):
        raise ValueError("experiment_metadata.json must contain a JSON object.")
    if not isinstance(labels, list) or not labels:
        raise ValueError("labels.json must contain a non-empty list of class names.")
    if not isinstance(meta.get("models"), list) or not meta["models"]:
        raise ValueError("The 'models' field is missing or invalid in experiment_metadata.json.")

    return meta, labels


try:
    META, CLASS_NAMES = load_metadata()
    MODEL_NAMES = META["models"]
    IMAGE_SIZE = int(META.get("image_size", 224))
    raw_weights = META.get("ensemble", {}).get("weights", {})
    if isinstance(raw_weights, dict):
        missing = [name for name in MODEL_NAMES if name not in raw_weights]
        if missing:
            raise ValueError(f"Missing ensemble weights for: {', '.join(missing)}")
        WEIGHTS = np.asarray([float(raw_weights[name]) for name in MODEL_NAMES], dtype=np.float32)
    elif isinstance(raw_weights, (list, tuple)):
        WEIGHTS = np.asarray(raw_weights, dtype=np.float32)
    else:
        raise ValueError("Ensemble weights must be a dictionary or list.")

    if len(WEIGHTS) != len(MODEL_NAMES) or not np.isfinite(WEIGHTS).all():
        raise ValueError("Ensemble weights do not match the model list or contain invalid values.")
    if np.any(WEIGHTS < 0) or float(WEIGHTS.sum()) <= 0:
        raise ValueError("Ensemble weights must be non-negative and have a positive sum.")
    WEIGHTS = WEIGHTS / WEIGHTS.sum()
    metadata_error = None
except Exception as exc:
    META, CLASS_NAMES, MODEL_NAMES = {}, [], []
    IMAGE_SIZE, WEIGHTS = 224, np.asarray([], dtype=np.float32)
    metadata_error = f"{type(exc).__name__}: {exc}"


@st.cache_resource
def load_keras_model(model_name):
    # Lazy import: TensorFlow is not loaded while the dashboard is starting.
    import tensorflow as tf

    model_path = ART / f"{model_name}.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return tf.keras.models.load_model(model_path, compile=False)


@st.cache_data
def load_csv(filename):
    path = ART / filename
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def get_tensorflow():
    import tensorflow as tf
    return tf


def prepare_image(pil_image):
    rgb = ImageOps.exif_transpose(pil_image).convert("RGB")
    resized = rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    if arr.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"Expected an {IMAGE_SIZE}x{IMAGE_SIZE} RGB image.")
    if not np.isfinite(arr).all() or arr.min() < 0 or arr.max() > 255:
        raise ValueError("Image pixel values must be in the range 0–255.")
    return rgb, np.expand_dims(arr, axis=0)


def normalize_probabilities(pred):
    tf = get_tensorflow()
    pred = np.asarray(pred, dtype=np.float32)
    if pred.ndim != 2 or pred.shape[0] != 1 or pred.shape[1] != len(CLASS_NAMES):
        raise ValueError(
            f"Model output shape {pred.shape} is invalid; expected (1, {len(CLASS_NAMES)})."
        )
    if not np.isfinite(pred).all():
        raise ValueError("Model returned non-finite values.")
    row = pred[0]
    if np.any(row < 0) or not np.isclose(row.sum(), 1.0, atol=0.05):
        row = tf.nn.softmax(row).numpy()
    else:
        row = row / row.sum()
    return row


def get_prediction(model, batch):
    return normalize_probabilities(model(batch, training=False).numpy())


def weighted_ensemble(probabilities):
    total = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    for name, weight in zip(MODEL_NAMES, WEIGHTS):
        total += float(weight) * probabilities[name]
    total = np.clip(total, 0, None)
    if float(total.sum()) <= 0:
        raise ValueError("Ensemble returned an invalid probability vector.")
    return total / total.sum()


def gradcam_for_nested_model(model, batch, class_index):
    tf = get_tensorflow()

    nested = [
        (i, layer) for i, layer in enumerate(model.layers)
        if isinstance(layer, tf.keras.Model)
    ]
    if not nested:
        raise RuntimeError("Could not find a nested CNN backbone in this saved model.")

    backbone_index, backbone = nested[-1]
    conv_layers = [
        layer for layer in backbone.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]
    if not conv_layers:
        raise RuntimeError("No Conv2D layer was found inside the model backbone.")
    target_layer = conv_layers[-1]

    node = backbone._inbound_nodes[-1]
    backbone_inputs = node.input_tensors
    if isinstance(backbone_inputs, (list, tuple)):
        backbone_inputs = backbone_inputs[0]

    prefix = tf.keras.Model(model.inputs, backbone_inputs)
    feature_extractor = tf.keras.Model(
        backbone.input, [target_layer.output, backbone.output]
    )

    with tf.GradientTape() as tape:
        preprocessed = prefix(batch, training=False)
        feature_maps, backbone_output = feature_extractor(preprocessed, training=False)
        x = backbone_output
        for layer in model.layers[backbone_index + 1:]:
            x = layer(x, training=False)
        score = x[:, class_index]

    grads = tape.gradient(score, feature_maps)
    if grads is None:
        raise RuntimeError("Gradients could not be calculated for the selected Grad-CAM layer.")

    channel_weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.reduce_sum(feature_maps * channel_weights, axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = tf.math.divide_no_nan(cam, tf.reduce_max(cam))
    return cam.numpy(), target_layer.name


def render_gradcam(original_rgb, heatmap, alpha=0.38):
    import matplotlib.pyplot as plt

    width, height = original_rgb.size
    heat = Image.fromarray(
        np.uint8(np.clip(heatmap, 0, 1) * 255)
    ).resize((width, height), Image.Resampling.BILINEAR)
    heat_arr = np.asarray(heat)
    colored = (
        plt.get_cmap("jet")(heat_arr / 255.0)[:, :, :3] * 255
    ).astype(np.uint8)
    base = np.asarray(original_rgb).astype(np.float32)
    overlay = np.clip(
        (1 - alpha) * base + alpha * colored.astype(np.float32), 0, 255
    ).astype(np.uint8)
    return Image.fromarray(overlay), Image.fromarray(colored)



def image_to_png_bytes(image):
    """Serialize a PIL image as PNG bytes for reliable Streamlit rendering."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def show_prediction(probabilities, title):
    idx = int(np.argmax(probabilities))
    confidence = float(probabilities[idx])
    st.subheader(title)
    a, b, c = st.columns(3)
    a.metric("Predicted class", CLASS_NAMES[idx])
    b.metric("Confidence", f"{confidence * 100:.2f}%")
    c.metric("Runner-up", CLASS_NAMES[int(np.argsort(probabilities)[-2])])

    result = pd.DataFrame({
        "Disease class": CLASS_NAMES,
        "Probability": probabilities,
    }).sort_values("Probability", ascending=False)
    st.bar_chart(result.set_index("Disease class"))
    display = result.copy()
    display["Probability"] = display["Probability"].map(lambda x: f"{x:.4f}")
    st.dataframe(display, width="stretch", hide_index=True)


# --------------------------- Sidebar and page header ---------------------------
st.sidebar.title("🌿 Project navigation")
page = st.sidebar.radio(
    "Open section",
    [
        "Disease prediction",
        "Project overview",
        "Model performance",
        "Dataset & methodology",
        "Research artifacts",
    ],
)
st.sidebar.caption("Research prototype • 11 sugarcane leaf classes")

st.title("🌿 Sugarcane Leaf Disease Classification")
st.write(
    "Upload a clear leaf image, select a trained model, and inspect the prediction "
    "with an optional Grad-CAM explanation."
)
st.info(
    "Research decision-support prototype. Predictions are not a substitute "
    "for expert agricultural diagnosis."
)

if metadata_error:
    st.error(f"Project metadata could not be loaded: {metadata_error}")
    st.info(
        "Check that experiment_metadata.json and labels.json are inside "
        "the sugarcane_complete_project folder."
    )
    st.stop()


# --------------------------- Disease prediction ---------------------------
if page == "Disease prediction":
    st.header("Upload and validate an image")
    left, right = st.columns([1, 1])

    with left:
        uploaded = st.file_uploader(
            "Choose a leaf image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Supported formats: JPG, JPEG, PNG, BMP and WEBP. Maximum file size: 10 MB.",
        )
        model_choice = st.selectbox(
            "Select prediction model",
            MODEL_NAMES + ["Weighted soft-voting ensemble"],
            index=1 if len(MODEL_NAMES) > 1 else 0,
        )
        use_gradcam = st.checkbox("Generate Grad-CAM heatmap and overlay", value=True)
        run = st.button("Analyze leaf image", type="primary", width="stretch")

    with right:
        st.markdown("**Input requirements**")
        st.markdown(
            f"- File type: JPG, JPEG, PNG, BMP or WEBP\n"
            f"- Maximum upload size: 10 MB\n"
            f"- Image is converted to RGB and resized to {IMAGE_SIZE} × {IMAGE_SIZE}\n"
            f"- Model input: float32 pixel values in the range 0–255\n"
            f"- Avoid blurry, very dark, tiny, or heavily obstructed leaf images"
        )

    if uploaded is not None:
        if uploaded.size > 10 * 1024 * 1024:
            st.error("Invalid input: file is larger than 10 MB. Please upload a smaller image.")
            st.stop()

        try:
            raw_bytes = uploaded.getvalue()
            if not raw_bytes:
                raise ValueError("The uploaded file is empty.")
            check_image = Image.open(io.BytesIO(raw_bytes))
            check_image.verify()
            original = Image.open(io.BytesIO(raw_bytes))
            original = ImageOps.exif_transpose(original).convert("RGB")
            if original.width < 32 or original.height < 32:
                raise ValueError("Image is too small. Upload an image at least 32 × 32 pixels.")
            
            # Display uploaded image using embedded Base64 PNG
            input_png = base64.b64encode(image_to_png_bytes(original)).decode("utf-8")

            st.markdown(
            f'<img src="data:image/png;base64,{input_png}" '
            'style="width:100%; height:auto; border-radius:10px;" />',
            unsafe_allow_html=True
            )

            st.caption(
            f"Validated input • {original.width} × {original.height} px"
            )
            st.success("Image file is valid and can be processed.")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"Invalid image input: {exc}")
            st.stop()

        if run:
            try:
                rgb, batch = prepare_image(original)
                with st.spinner("Loading model and analyzing image..."):
                    if model_choice == "Weighted soft-voting ensemble":
                        probabilities = {}
                        model_objects = {}
                        for name in MODEL_NAMES:
                            model_objects[name] = load_keras_model(name)
                            probabilities[name] = get_prediction(model_objects[name], batch)

                        final_prob = weighted_ensemble(probabilities)
                        st.success("Ensemble prediction completed.")
                        show_prediction(final_prob, "Weighted soft-voting ensemble result")

                        with st.expander("View individual model predictions"):
                            for name in MODEL_NAMES:
                                show_prediction(probabilities[name], name)

                        grad_model_name = MODEL_NAMES[int(np.argmax(WEIGHTS))]
                        grad_model = model_objects[grad_model_name]
                        grad_class = int(np.argmax(final_prob))
                    else:
                        grad_model_name = model_choice
                        grad_model = load_keras_model(grad_model_name)
                        final_prob = get_prediction(grad_model, batch)
                        st.success(f"{grad_model_name} prediction completed.")
                        show_prediction(final_prob, grad_model_name)
                        grad_class = int(np.argmax(final_prob))

                if use_gradcam:
                    st.subheader(f"Grad-CAM explainability • {grad_model_name}")
                    try:
                        with st.spinner("Generating Grad-CAM explanation..."):
                            cam, layer_name = gradcam_for_nested_model(
                                grad_model, batch, grad_class
                            )
                            overlay, heat_image = render_gradcam(rgb, cam)

                                         # Convert images to PNG and encode as Base64
                        original_png = base64.b64encode(
                            image_to_png_bytes(rgb)
                        ).decode("utf-8")

                        heatmap_png = base64.b64encode(
                            image_to_png_bytes(heat_image)
                        ).decode("utf-8")

                        overlay_png = base64.b64encode(
                            image_to_png_bytes(overlay)
                        ).decode("utf-8")

                        st.success("Grad-CAM images generated successfully.")

                        c1, c2, c3 = st.columns(3)

                        with c1:
                            st.markdown(
                                f'<img src="data:image/png;base64,{original_png}" '
                                'style="width:100%;"/>',
                                unsafe_allow_html=True
                            )
                            st.caption("Original leaf")

                        with c2:
                            st.markdown(
                                f'<img src="data:image/png;base64,{heatmap_png}" '
                                'style="width:100%;"/>',
                                unsafe_allow_html=True
                            )
                            st.caption(f"Grad-CAM heatmap • {layer_name}")

                        with c3:
                            st.markdown(
                                f'<img src="data:image/png;base64,{overlay_png}" '
                                'style="width:100%;"/>',
                                unsafe_allow_html=True
                            )
                            st.caption("Overlay")
                        st.caption(
                            f"Explanation generated for predicted class: {CLASS_NAMES[grad_class]}. "
                            "Highlighted regions indicate image areas that influenced the selected "
                            "model output; they are not a lesion segmentation mask."
                        )
                    except Exception as exc:
                        st.warning(
                            f"Prediction succeeded, but Grad-CAM could not be generated: "
                            f"{type(exc).__name__}: {exc}"
                        )
                        st.caption(
                            "The prediction remains available. Grad-CAM compatibility depends "
                            "on the saved model graph."
                        )
            except Exception as exc:
                st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
                st.info(
                    "Check the model file, input preprocessing contract, and TensorFlow "
                    "environment. The dashboard itself should remain available."
                )


# --------------------------- Project overview ---------------------------
elif page == "Project overview":
    st.header("Project overview")
    st.markdown(
        "This project classifies sugarcane leaf images into 11 disease/condition "
        "categories using transfer-learning CNN models. It compares EfficientNetB0, "
        "MobileNetV2 and MobileNetV3Large, alongside ensemble strategies and "
        "Logistic Regression stacking."
    )
    cols = st.columns(4)
    cols[0].metric("Total dataset images", "6,748")
    cols[1].metric("Disease classes", str(len(CLASS_NAMES)))
    cols[2].metric("Input size", f"{IMAGE_SIZE} × {IMAGE_SIZE}")
    cols[3].metric("Random seed", str(META.get("seed", 42)))
    st.subheader("Available classes")
    st.write(", ".join(CLASS_NAMES))
    st.subheader("Model and ensemble configuration")
    st.write("Models:", ", ".join(MODEL_NAMES))
    st.write("Ensemble:", META.get("ensemble", {}).get("method", "Not specified"))
    st.json(META.get("ensemble", {}).get("weights", {}))


# --------------------------- Model performance ---------------------------
elif page == "Model performance":
    st.header("Held-out test-set performance")
    st.warning(
        "The metrics below describe the supplied experiment results, not predictions "
        "for an uploaded image."
    )
    metrics = load_csv("FINAL_test_model_comparison.csv")
    if not metrics.empty:
        display = metrics.copy()
        for col in display.columns:
            if col != "method":
                display[col] = pd.to_numeric(display[col], errors="coerce").map(
                    lambda x: f"{x:.4f}" if pd.notna(x) else ""
                )
        st.dataframe(display, width="stretch", hide_index=True)
        raw = load_csv("FINAL_test_model_comparison.csv")
        if "method" in raw.columns and "macro_f1" in raw.columns:
            st.subheader("Test macro-F1 comparison")
            st.bar_chart(raw.set_index("method")[["macro_f1"]])
    else:
        st.info("FINAL_test_model_comparison.csv was not found.")

    st.subheader("Model size and measured latency")
    size_df = load_csv("model_size_latency.csv")
    if not size_df.empty:
        st.dataframe(size_df, width="stretch", hide_index=True)

    st.subheader("Confusion matrices")
    cm_names = [
        "confusion_matrix_EfficientNetB0.png",
        "confusion_matrix_MobileNetV2.png",
        "confusion_matrix_MobileNetV3Large.png",
        "confusion_matrix_Weighted_soft_voting.png",
        "confusion_matrix_Equal_soft_voting.png",
        "confusion_matrix_Hard_voting.png",
        "confusion_matrix_Logistic_Regression_stacking.png",
    ]
    for name in cm_names:
        path = ART / name
        if path.exists():
            with st.expander(name.replace("confusion_matrix_", "").replace(".png", "")):
                st.image(str(path), width="stretch")


# --------------------------- Dataset and methodology ---------------------------
elif page == "Dataset & methodology":
    st.header("Dataset and methodology")
    split = META.get("split", {})
    st.markdown(
        f"**Dataset:** `{META.get('dataset_id', 'Not specified')}`\n\n"
        f"**Dataset split:** training {split.get('train', 'N/A')}, "
        f"validation {split.get('validation', 'N/A')}, "
        f"and test {split.get('test', 'N/A')} images.\n\n"
        f"**Input contract:** {META.get('input_contract', 'Not specified')}.\n\n"
        f"**Preprocessing:** images are converted to RGB and resized to "
        f"{IMAGE_SIZE} × {IMAGE_SIZE}. The saved model files contain the "
        "model-specific preprocessing used in the project."
    )

    st.subheader("Class distribution")
    counts = load_csv("EDA_class_distribution.csv")
    if not counts.empty:
        st.dataframe(counts, width="stretch", hide_index=True)
        st.bar_chart(counts.set_index(counts.columns[0]))

    st.subheader("Train / validation / test counts")
    split_df = load_csv("EDA_train_validation_test_class_counts.csv")
    if not split_df.empty:
        st.dataframe(split_df, width="stretch", hide_index=True)

    st.subheader("Research workflow")
    st.markdown(
        "1. Load and inspect the sugarcane leaf image dataset.\n"
        "2. Convert images to RGB and resize to 224 × 224.\n"
        "3. Train and evaluate three transfer-learning CNN architectures.\n"
        "4. Compare individual classifiers and ensemble strategies.\n"
        "5. Select validation-optimized weighted soft voting weights.\n"
        "6. Evaluate final approaches on the held-out test split."
    )


# --------------------------- Research artifacts ---------------------------
elif page == "Research artifacts":
    st.header("Research artifacts")
    artifact_names = [
        "experiment_metadata.json",
        "trained_model_information.json",
        "ensemble_weights.json",
        "validation_individual_metrics.csv",
        "validation_all_methods.csv",
        "FINAL_test_model_comparison.csv",
        "weighted_ensemble_per_class_report.csv",
        "weighted_ensemble_error_analysis.csv",
        "model_size_latency.csv",
        "EDA_class_distribution.csv",
        "EDA_image_dimensions.csv",
        "EDA_train_validation_test_class_counts.csv",
    ]

    found_any = False
    for name in artifact_names:
        path = ART / name
        if path.exists():
            found_any = True
            with st.expander(name):
                if name.endswith(".csv"):
                    st.dataframe(pd.read_csv(path), width="stretch")
                elif name.endswith(".json"):
                    st.json(json.loads(path.read_text(encoding="utf-8")))
                st.download_button(
                    f"Download {name}",
                    data=path.read_bytes(),
                    file_name=name,
                    key=f"download_{name}",
                )
    if not found_any:
        st.info("No listed research artifacts were found in the project folder.")

st.sidebar.divider()
st.sidebar.caption(
    "Model files and experiment artifacts are loaded locally from the project bundle."
)
st.caption(
    "For research use. Verify model behavior on representative field images "
    "before operational deployment."
)
