import os
import json
import argparse
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt


def load_class_names(val_dir):
    return sorted([d for d in os.listdir(val_dir) if os.path.isdir(os.path.join(val_dir, d))])


def load_dataset(val_dir, class_names, img_size=(128, 128), limit_per_class=None):
    images, labels, paths = [], [], []
    for idx, cls in enumerate(class_names):
        cls_dir = os.path.join(val_dir, cls)
        files = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        files.sort()
        if limit_per_class:
            files = files[:limit_per_class]
        for fn in files:
            path = os.path.join(cls_dir, fn)
            try:
                img = tf.keras.utils.load_img(path, target_size=img_size)
                arr = tf.keras.utils.img_to_array(img) / 255.0
                images.append(arr)
                labels.append(idx)
                paths.append(path)
            except Exception:
                pass
    return np.array(images, dtype="float32"), np.array(labels), paths


def plot_confusion_matrix(cm, class_names, out_path):
    fig_size = max(10, len(class_names) * 0.35)
    plt.figure(figsize=(fig_size, fig_size))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix - Plant Disease Detection")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=90, fontsize=6)
    plt.yticks(ticks, class_names, fontsize=6)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate plant disease model")
    parser.add_argument("--model", default="plant_disease_model.h5")
    parser.add_argument("--val_dir", default=os.path.join("project", "PlantVillage", "val"))
    parser.add_argument("--out_dir", default="evaluation")
    parser.add_argument("--limit_per_class", type=int, default=None, help="Optional limit for quick evaluation")
    args = parser.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    model_path = args.model if os.path.isabs(args.model) else os.path.join(base, args.model)
    val_dir = args.val_dir if os.path.isabs(args.val_dir) else os.path.join(base, args.val_dir)
    out_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(base, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not os.path.exists(val_dir):
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")

    class_names = load_class_names(val_dir)
    print(f"Classes: {len(class_names)}")
    model = tf.keras.models.load_model(model_path)
    X, y_true, _ = load_dataset(val_dir, class_names, limit_per_class=args.limit_per_class)
    print(f"Samples: {len(y_true)}")
    if len(y_true) == 0:
        raise RuntimeError("No validation images loaded.")

    preds = model.predict(X, batch_size=32, verbose=1)
    y_pred = np.argmax(preds, axis=1)

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    report_path = os.path.join(out_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Overall Accuracy: {acc:.4f}\n\n")
        f.write(report)

    summary = {
        "overall_accuracy": acc,
        "num_classes": len(class_names),
        "num_samples": int(len(y_true)),
        "model_path": model_path,
        "val_dir": val_dir,
    }
    with open(os.path.join(out_dir, "evaluation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, cm_path)

    print(f"Overall Accuracy: {acc:.4f}")
    print(f"Saved: {report_path}")
    print(f"Saved: {cm_path}")
    print(f"Saved: {os.path.join(out_dir, 'evaluation_summary.json')}")


if __name__ == "__main__":
    main()