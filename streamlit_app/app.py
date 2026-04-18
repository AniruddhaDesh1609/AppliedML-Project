import random
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import datasets, transforms


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app_helpers import (  # noqa: E402
    CIFAR10_MEAN,
    CIFAR10_STD,
    DATA_DIR,
    METRICS_DIR,
    PLOTS_DIR,
    SAVED_MODELS_DIR,
    available_plots,
    class_names,
    experiment_manifest,
    load_csv,
    load_json,
    load_text,
    model_comparison,
    plot_path,
    project_narrative,
)
from models import build_model  # noqa: E402


st.set_page_config(page_title="Residual Learning on CIFAR-10", layout="wide")

CLASS_NAMES = class_names()
INFERENCE_DEVICE = torch.device("cpu")


def fallback_manifest():
    return {
        "models": [],
        "plot_groups": {
            "training_curves": [
                "training_loss_curves.png",
                "validation_loss_curves.png",
                "training_accuracy_curves.png",
                "validation_accuracy_curves.png",
                "gradient_norm_mean_curves.png",
                "gradient_norm_first_curves.png",
                "gradient_norm_last_curves.png",
            ],
            "comparison_plots": [
                "final_validation_accuracy_comparison.png",
                "best_validation_accuracy_comparison.png",
                "final_validation_loss_comparison.png",
                "final_test_accuracy_comparison.png",
                "final_test_loss_comparison.png",
                "training_time_comparison.png",
                "parameter_count_comparison.png",
                "validation_summary_heatmap.png",
            ],
            "evaluation_plots": [
                "per_class_accuracy_comparison.png",
                "misclassification_distribution_comparison.png",
                "confidence_distribution.png",
                "residual_block_diagram.png",
                "class_distribution.png",
                "sample_images_by_class.png",
                "augmentation_examples.png",
            ],
        },
    }


def resolve_project_path(relative_path):
    if not relative_path:
        return None
    path = ROOT / relative_path
    return path if path.exists() else None


def preprocess_image(image):
    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    return transform(image).unsqueeze(0)


@st.cache_resource(show_spinner=False)
def load_models(manifest_payload):
    models = {}
    for model_info in manifest_payload.get("models", []):
        checkpoint_path = resolve_project_path(model_info.get("checkpoint_path"))
        if checkpoint_path is None:
            continue
        checkpoint = torch.load(checkpoint_path, map_location=INFERENCE_DEVICE)
        model = build_model(model_info["model_type"], **model_info["model_kwargs"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(INFERENCE_DEVICE)
        model.eval()
        models[model_info["display_name"]] = model
    return models


@st.cache_resource(show_spinner=False)
def load_cifar10_test_dataset():
    return datasets.CIFAR10(root=DATA_DIR, train=False, download=True)


def ensure_gallery(dataset, gallery_size=12):
    if "gallery_indices" not in st.session_state:
        st.session_state.gallery_indices = random.sample(range(len(dataset)), gallery_size)
    if "selected_sample_idx" not in st.session_state:
        st.session_state.selected_sample_idx = st.session_state.gallery_indices[0]


def refresh_gallery(dataset, gallery_size=12):
    st.session_state.gallery_indices = random.sample(range(len(dataset)), gallery_size)
    st.session_state.selected_sample_idx = st.session_state.gallery_indices[0]


def sample_label(sample_idx, dataset):
    _, label = dataset[sample_idx]
    return f"#{sample_idx} | {CLASS_NAMES[label]}"


def render_sample_selector(dataset):
    ensure_gallery(dataset)
    control_cols = st.columns([1, 1, 2])
    with control_cols[0]:
        if st.button("New Gallery", use_container_width=True):
            refresh_gallery(dataset)
    with control_cols[1]:
        if st.button("Pick Random", use_container_width=True):
            st.session_state.selected_sample_idx = random.choice(st.session_state.gallery_indices)
    with control_cols[2]:
        selected_idx = st.selectbox(
            "Selected test image",
            options=st.session_state.gallery_indices,
            format_func=lambda idx: sample_label(idx, dataset),
            index=st.session_state.gallery_indices.index(st.session_state.selected_sample_idx),
        )
        st.session_state.selected_sample_idx = selected_idx

    gallery_cols = st.columns(4)
    for position, sample_idx in enumerate(st.session_state.gallery_indices):
        image, _ = dataset[sample_idx]
        with gallery_cols[position % 4]:
            st.image(image, caption=sample_label(sample_idx, dataset), use_container_width=True)
            if st.button("Select", key=f"select_sample_{sample_idx}", use_container_width=True):
                st.session_state.selected_sample_idx = sample_idx

    selected_image, selected_label = dataset[st.session_state.selected_sample_idx]
    return {
        "image": selected_image,
        "true_label": CLASS_NAMES[selected_label],
        "source_name": f"Test sample #{st.session_state.selected_sample_idx}",
    }


def render_upload_selector():
    uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    if uploaded_file is None:
        return None
    image = Image.open(uploaded_file).convert("RGB")
    return {
        "image": image,
        "true_label": None,
        "source_name": uploaded_file.name,
    }


def predict_image(model, image):
    image_tensor = preprocess_image(image).to(INFERENCE_DEVICE)
    with torch.inference_mode():
        probabilities = torch.softmax(model(image_tensor), dim=1).squeeze(0).cpu()
    top_probabilities, top_indices = torch.topk(probabilities, k=3)
    top_rows = [
        {"Class": CLASS_NAMES[class_index], "Probability": float(probability)}
        for probability, class_index in zip(top_probabilities.tolist(), top_indices.tolist())
    ]
    predicted_index = int(top_indices[0].item())
    return {
        "predicted_label": CLASS_NAMES[predicted_index],
        "confidence": float(top_probabilities[0].item()),
        "top_rows": top_rows,
    }


def render_prediction_card(container, model_name, prediction, true_label=None):
    with container:
        st.subheader(model_name)
        metric_cols = st.columns(3 if true_label else 2)
        metric_cols[0].metric("Prediction", prediction["predicted_label"])
        metric_cols[1].metric("Confidence", f"{prediction['confidence']:.2%}")
        if true_label:
            metric_cols[2].metric("True Label", true_label)
            verdict = "Correct" if prediction["predicted_label"] == true_label else "Incorrect"
            st.write(f"Result: {verdict}")
        top_df = pd.DataFrame(prediction["top_rows"]).set_index("Class")
        st.bar_chart(top_df)
        table_df = pd.DataFrame(prediction["top_rows"])
        table_df["Probability"] = table_df["Probability"].map(lambda value: f"{value:.2%}")
        st.dataframe(table_df, hide_index=True, use_container_width=True)


def render_plot_grid(filenames, columns_per_row=2):
    available = [plot_path(name) for name in filenames if plot_path(name)]
    if not available:
        return False
    columns = st.columns(columns_per_row)
    for index, path in enumerate(available):
        columns[index % columns_per_row].image(
            str(path),
            caption=path.name.replace("_", " ").replace(".png", "").title(),
            use_container_width=True,
        )
    return True


def render_confusion_matrices(model_infos):
    if not model_infos:
        st.info("No model metadata found.")
        return
    columns = st.columns(min(len(model_infos), 3))
    shown = False
    for index, model_info in enumerate(model_infos):
        path = resolve_project_path(model_info.get("confusion_matrix_plot"))
        if path:
            columns[index % len(columns)].image(str(path), caption=f"{model_info['display_name']} confusion matrix", use_container_width=True)
            shown = True
    if not shown:
        st.info("Confusion matrices appear after the notebook finishes evaluation.")


manifest = experiment_manifest()
if not manifest.get("models"):
    manifest = fallback_manifest()

narrative = project_narrative()
comparison = model_comparison()
dataset_summary = load_json(METRICS_DIR / "dataset_summary.json", default=None)
final_summary = load_json(METRICS_DIR / "final_summary.json", default={})
model_design = load_csv(METRICS_DIR / "model_design.csv")
interpretation_text = load_text(METRICS_DIR / "interpretation.md", default="")
models = load_models(manifest)
model_infos = manifest.get("models", [])
available_model_names = [model_info["display_name"] for model_info in model_infos if model_info["display_name"] in models]

st.title(narrative.get("title", "Residual Learning on CIFAR-10"))
st.write(
    narrative.get(
        "objective",
        "A paper-inspired study of how depth and residual connections affect CIFAR-10 optimization and accuracy.",
    )
)

with st.sidebar:
    st.header("Demo Controls")
    source_mode = st.radio("Image source", ["Select from app", "Upload image"], horizontal=False)
    default_selection = available_model_names[: min(3, len(available_model_names))]
    selected_models = st.multiselect(
        "Prediction models",
        options=available_model_names,
        default=default_selection,
    )
    st.caption(f"Inference device: {INFERENCE_DEVICE}")
    if source_mode == "Upload image":
        st.caption("Uploaded images are resized to 32x32 and normalized like CIFAR-10.")

if dataset_summary:
    metric_cols = st.columns(5)
    metric_cols[0].metric("Train Images", f"{dataset_summary.get('train_size', dataset_summary.get('official_train_size', 0)):,}")
    metric_cols[1].metric("Validation Images", f"{dataset_summary.get('validation_size', 0):,}")
    metric_cols[2].metric("Test Images", f"{dataset_summary.get('test_size', 0):,}")
    metric_cols[3].metric("Classes", dataset_summary.get("num_classes", len(CLASS_NAMES)))
    metric_cols[4].metric("Tracked Models", len(model_infos))

if final_summary:
    highlight_cols = st.columns(3)
    highlight_cols[0].metric("Best Model", final_summary.get("best_model", "Unavailable"))
    if "best_final_test_accuracy" in final_summary:
        highlight_cols[1].metric("Best Test Accuracy", f"{final_summary['best_final_test_accuracy']:.3f}")
    if "residual_minus_deep_plain_test_accuracy" in final_summary:
        highlight_cols[2].metric("Residual vs Deep Plain", f"{final_summary['residual_minus_deep_plain_test_accuracy']:+.3f}")

tab_demo, tab_study, tab_results, tab_eval, tab_artifacts = st.tabs(
    ["Interactive Demo", "Study Design", "Results", "Detailed Evaluation", "Artifacts"]
)

with tab_demo:
    st.header("Interactive Prediction")
    if not models:
        st.error("Saved checkpoints were not found. Run the notebook first to generate model files.")
    elif not selected_models:
        st.info("Select at least one model in the sidebar.")
    else:
        payload = None
        left_col, right_col = st.columns([1.2, 1.0])
        with left_col:
            if source_mode == "Select from app":
                payload = render_sample_selector(load_cifar10_test_dataset())
            else:
                payload = render_upload_selector()
                if payload is None:
                    st.info("Upload a PNG or JPG image to run live prediction.")
        with right_col:
            if payload is not None:
                st.image(payload["image"], caption=payload["source_name"], use_container_width=True)
                if payload["true_label"]:
                    st.write(f"True label: `{payload['true_label']}`")
                else:
                    st.write("True label is unavailable for uploaded images.")
        if payload is not None:
            prediction_results = {
                model_name: predict_image(models[model_name], payload["image"])
                for model_name in selected_models
                if model_name in models
            }
            card_columns = st.columns(min(len(prediction_results), 3))
            for index, (model_name, prediction) in enumerate(prediction_results.items()):
                render_prediction_card(card_columns[index % len(card_columns)], model_name, prediction, payload["true_label"])

    st.header("Key Findings")
    findings = narrative.get("key_findings", [])
    if findings:
        for finding in findings:
            st.write(f"- {finding}")
    takeaway = narrative.get("takeaway")
    if takeaway:
        st.info(takeaway)

with tab_study:
    st.header("Research Questions")
    for question in narrative.get("research_questions", []):
        st.write(f"- {question}")

    st.subheader("Residual Learning")
    st.latex(r"H(x) = F(x) + x")
    st.write(
        "The deep plain and residual models use a closely matched stage layout. The main difference is that the residual network adds identity or projection shortcuts, which provide a direct information path through deeper layers."
    )
    residual_plot = plot_path("residual_block_diagram.png")
    if residual_plot:
        st.image(str(residual_plot), caption="Residual block diagram", use_container_width=True)

    st.subheader("Model Design")
    if model_design is not None:
        st.dataframe(model_design, hide_index=True, use_container_width=True)
    else:
        st.info("Run the notebook to generate the model design table.")

    st.subheader("Dataset Summary")
    class_distribution_plot = plot_path("class_distribution.png")
    if class_distribution_plot:
        st.image(str(class_distribution_plot), caption="CIFAR-10 class distribution", use_container_width=True)

with tab_results:
    st.header("Model Comparison")
    if comparison is not None:
        st.dataframe(comparison, hide_index=True, use_container_width=True)
    else:
        st.info("Run the notebook to generate the comparison table.")

    plot_groups = manifest.get("plot_groups", {})
    st.subheader("Training Curves")
    if not render_plot_grid(plot_groups.get("training_curves", []), columns_per_row=2):
        st.info("Training curves appear after the notebook finishes training.")

    st.subheader("Comparison Plots")
    if not render_plot_grid(plot_groups.get("comparison_plots", []), columns_per_row=2):
        st.info("Comparison plots appear after the notebook finishes analysis.")

    if interpretation_text:
        st.subheader("Interpretation")
        st.markdown(interpretation_text)

with tab_eval:
    st.header("Detailed Evaluation")
    eval_tabs = st.tabs(["Confusion Matrices", "Per-Class and Errors", "Prediction Examples", "Classification Reports"])

    with eval_tabs[0]:
        render_confusion_matrices(model_infos)

    with eval_tabs[1]:
        major_eval_plots = ["per_class_accuracy_comparison.png", "misclassification_distribution_comparison.png", "confidence_distribution.png"]
        if not render_plot_grid(major_eval_plots, columns_per_row=2):
            st.info("Detailed evaluation plots appear after the notebook finishes.")

    with eval_tabs[2]:
        shown = False
        columns = st.columns(2)
        for index, model_info in enumerate(model_infos):
            for relative_key in ["correct_predictions_plot", "misclassified_plot"]:
                path = resolve_project_path(model_info.get(relative_key))
                if path:
                    columns[(2 * index + (0 if relative_key == "correct_predictions_plot" else 1)) % 2].image(
                        str(path),
                        caption=path.name.replace("_", " ").replace(".png", "").title(),
                        use_container_width=True,
                    )
                    shown = True
        if not shown:
            st.info("Prediction example grids appear after the notebook finishes.")

    with eval_tabs[3]:
        if model_infos:
            report_model = st.selectbox("Classification report", options=[info["display_name"] for info in model_infos])
            selected_info = next(info for info in model_infos if info["display_name"] == report_model)
            report_path = resolve_project_path(selected_info.get("classification_report_json"))
            if report_path:
                report = load_json(report_path, default={})
                if report:
                    report_df = pd.DataFrame(report).T.round(3)
                    st.dataframe(report_df, use_container_width=True)
                else:
                    st.info("Classification report file is empty.")
            else:
                st.info("Run the notebook to generate classification reports.")

with tab_artifacts:
    st.header("Saved Artifacts")
    info_cols = st.columns(3)
    info_cols[0].write(f"Metrics: `{METRICS_DIR}`")
    info_cols[1].write(f"Plots: `{PLOTS_DIR}`")
    info_cols[2].write(f"Models: `{SAVED_MODELS_DIR}`")

    checkpoints = sorted(SAVED_MODELS_DIR.glob("*.pt")) if SAVED_MODELS_DIR.exists() else []
    if checkpoints:
        st.write("Checkpoints:", ", ".join(path.name for path in checkpoints))

    with st.expander("Available plot files"):
        plots = available_plots()
        if plots:
            for path in plots:
                st.write(path.name)
        else:
            st.write("No plot files found yet.")
