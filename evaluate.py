"""
evaluate.py
───────────
Comprehensive evaluation of the trained model:
  - Accuracy, Precision, Recall, F1-score (per-class + macro)
  - Confusion matrix (normalized & raw)
  - ROC-AUC per class (one-vs-rest)
  - Grad-CAM visualisation for explainability

Run:
    python evaluate.py --model models/skin_classifier_final.keras \
                       --csv data/HAM10000_metadata.csv \
                       --img_dir data/images_part1 data/images_part2
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from data_preprocessing import load_metadata, split_data, build_dataset

# ──────────────────────────────────────────────
CLASS_NAMES = ["Melanoma", "Eczema-like Nevi",
               "Psoriasis-like Keratosis", "Acne / AK"]
# ──────────────────────────────────────────────


# ──────────────────────────────────────────────
# 1. GET PREDICTIONS
# ──────────────────────────────────────────────
def get_predictions(model: tf.keras.Model,
                    dataset: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """
    Run inference over the entire dataset.
    Returns:
        y_true : (N,) integer ground-truth labels
        y_pred : (N, num_classes) softmax probabilities
    """
    y_true_list, y_pred_list = [], []

    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        y_pred_list.append(preds)
        y_true_list.append(labels.numpy())

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)
    return y_true, y_pred


# ──────────────────────────────────────────────
# 2. CLASSIFICATION REPORT
# ──────────────────────────────────────────────
def print_classification_report(y_true: np.ndarray,
                                 y_pred_prob: np.ndarray) -> dict:
    """Print and return per-class + macro metrics."""
    y_pred = np.argmax(y_pred_prob, axis=1)

    report = classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    print("\n" + "═"*60)
    print("CLASSIFICATION REPORT")
    print("═"*60)
    print(classification_report(
        y_true, y_pred,
        target_names=CLASS_NAMES,
        zero_division=0,
    ))

    print(f"  Macro Avg  → Precision: {report['macro avg']['precision']:.4f} | "
          f"Recall: {report['macro avg']['recall']:.4f} | "
          f"F1: {report['macro avg']['f1-score']:.4f}")
    print(f"  Accuracy   → {report['accuracy']:.4f}")
    return report


# ──────────────────────────────────────────────
# 3. CONFUSION MATRIX
# ──────────────────────────────────────────────
def plot_confusion_matrix(y_true: np.ndarray,
                          y_pred_prob: np.ndarray,
                          output_dir: str):
    """
    Plot both raw-count and row-normalized confusion matrices side-by-side.
    Normalization highlights per-class recall even when classes are imbalanced.
    """
    y_pred = np.argmax(y_pred_prob, axis=1)
    cm_raw  = confusion_matrix(y_true, y_pred)
    cm_norm = cm_raw.astype(float) / cm_raw.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Confusion Matrix", fontsize=16, fontweight="bold")

    for ax, cm, title, fmt in zip(
        axes,
        [cm_raw, cm_norm],
        ["Raw Counts", "Normalized (Row)"],
        ["d", ".2f"],
    ):
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=ax,
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(title, fontsize=12)
        ax.set_ylabel("True Label", fontsize=10)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.tick_params(axis="x", rotation=30)
        ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 Confusion matrix saved → {path}")


# ──────────────────────────────────────────────
# 4. ROC-AUC (one-vs-rest)
# ──────────────────────────────────────────────
def plot_roc_curves(y_true: np.ndarray,
                    y_pred_prob: np.ndarray,
                    output_dir: str):
    """
    One-vs-Rest ROC curves for all classes.
    Macro-average AUC indicates overall discriminative power.
    """
    n_classes = y_pred_prob.shape[1]
    y_bin     = label_binarize(y_true, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(8, 6))
    colors  = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]

    aucs = []
    for i, (name, color) in enumerate(zip(CLASS_NAMES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_pred_prob[:, i])
        auc         = roc_auc_score(y_bin[:, i], y_pred_prob[:, i])
        aucs.append(auc)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f"{name} (AUC = {auc:.3f})")

    macro_auc = np.mean(aucs)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC = 0.500)")
    ax.set_title(f"ROC Curves — Macro AUC = {macro_auc:.3f}", fontsize=13)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)

    path = os.path.join(output_dir, "roc_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 ROC curves saved → {path}")
    print(f"   Macro AUC: {macro_auc:.4f}")
    return macro_auc


# ──────────────────────────────────────────────
# 5. GRAD-CAM (Explainability)
# ──────────────────────────────────────────────
def grad_cam(model: tf.keras.Model,
             image: np.ndarray,
             pred_class: int,
             layer_name: str = "Conv_1") -> np.ndarray:
    """
    Gradient-weighted Class Activation Mapping.
    Highlights image regions that most influenced the predicted class.

    Args:
        model      : Trained Keras model
        image      : Preprocessed image array of shape (1, H, W, 3)
        pred_class : Class index to explain
        layer_name : Name of the last convolutional layer

    Returns:
        Heatmap array of shape (H, W) normalized to [0, 1]
    """
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image, training=False)
        loss = predictions[:, pred_class]

    grads   = tape.gradient(loss, conv_outputs)
    pooled  = tf.reduce_mean(grads, axis=(0, 1, 2))    # global avg pool of gradients
    cam     = conv_outputs[0] @ pooled[..., tf.newaxis]
    cam     = tf.squeeze(cam)
    cam     = tf.maximum(cam, 0) / (tf.math.reduce_max(cam) + 1e-8)
    return cam.numpy()


def visualize_grad_cam(model, image_array, output_dir: str, sample_idx: int = 0):
    """
    Overlay Grad-CAM heatmap on original image and save figure.
    """
    import cv2

    # Get prediction
    pred_prob  = model.predict(image_array, verbose=0)[0]
    pred_class = np.argmax(pred_prob)

    # Try to find last conv layer automatically
    last_conv = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer.name
            break

    if last_conv is None:
        print("⚠️  Could not find Conv2D layer for Grad-CAM")
        return

    heatmap = grad_cam(model, image_array, pred_class, layer_name=last_conv)

    # Resize heatmap to image size
    img      = image_array[0]
    h, w     = img.shape[:2]
    heatmap  = cv2.resize(heatmap, (w, h))
    heatmap  = np.uint8(255 * heatmap)
    heatmap  = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap  = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay  = (img * 255).astype(np.uint8)
    blended  = cv2.addWeighted(overlay, 0.6, heatmap, 0.4, 0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(overlay);           axes[0].set_title("Original Image")
    axes[1].imshow(heatmap);           axes[1].set_title("Grad-CAM Heatmap")
    axes[2].imshow(blended);           axes[2].set_title(
        f"Overlay\nPred: {CLASS_NAMES[pred_class]} ({pred_prob[pred_class]:.2%})"
    )
    for ax in axes: ax.axis("off")

    plt.tight_layout()
    path = os.path.join(output_dir, f"gradcam_sample_{sample_idx}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"🔍 Grad-CAM saved → {path}")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def evaluate(args):
    os.makedirs(args.output, exist_ok=True)

    # Load model
    print(f"Loading model from {args.model} ...")
    model = tf.keras.models.load_model(args.model)

    # Prepare test set
    df = load_metadata(args.csv, args.img_dir)
    _, _, test_df = split_data(df)
    test_ds = build_dataset(test_df, training=False)

    # Predictions
    print("Running inference on test set ...")
    y_true, y_pred_prob = get_predictions(model, test_ds)

    # Metrics
    report   = print_classification_report(y_true, y_pred_prob)
    macro_auc = plot_roc_curves(y_true, y_pred_prob, args.output)
    plot_confusion_matrix(y_true, y_pred_prob, args.output)

    print(f"\n📈 Summary")
    print(f"   Accuracy  : {report['accuracy']:.4f}")
    print(f"   Macro F1  : {report['macro avg']['f1-score']:.4f}")
    print(f"   Macro AUC : {macro_auc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   required=True)
    parser.add_argument("--csv",     required=True)
    parser.add_argument("--img_dir", required=True, nargs="+")
    parser.add_argument("--output",  default="evaluation/")
    args = parser.parse_args()
    evaluate(args)
