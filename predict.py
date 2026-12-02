import os
import argparse
import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(BASE_DIR, "plant_disease_model.h5")
DEFAULT_VAL = os.path.join(BASE_DIR, "project", "PlantVillage", "val")


def load_class_names(dataset_path):
    return sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])


def predict_image(model_path, img_path, dataset_path):
    model = tf.keras.models.load_model(model_path)
    class_names = load_class_names(dataset_path)
    img = tf.keras.utils.load_img(img_path, target_size=(128, 128))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    prediction = model.predict(img_array, verbose=0)
    idx = int(np.argmax(prediction))
    confidence = float(np.max(prediction))
    label = class_names[idx] if idx < len(class_names) else f"Unknown({idx})"
    return label, confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict plant disease from a leaf image")
    parser.add_argument("image", nargs="?", help="Path to image file")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--val_dir", default=DEFAULT_VAL)
    args = parser.parse_args()

    img_path = args.image
    if not img_path:
        # default sample if exists
        sample = os.path.join(args.val_dir, "Apple___Black_rot")
        if os.path.isdir(sample):
            files = [f for f in os.listdir(sample) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            img_path = os.path.join(sample, files[0]) if files else None
    if not img_path or not os.path.exists(img_path):
        raise SystemExit("Please provide a valid image path.")

    label, confidence = predict_image(args.model, img_path, args.val_dir)
    print(f"Predicted Disease: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")