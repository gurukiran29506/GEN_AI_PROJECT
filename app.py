import os
import io
import base64
import random
import json
from flask import Flask, render_template, request, jsonify
import numpy as np
import tensorflow as tf

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from llm_service import generate_management_advice, chat_response, get_llm_status, DISCLAIMER

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "plant_disease_model.h5")
DATASET_PATH = os.path.join(BASE_DIR, "project", "PlantVillage", "val")
DISEASE_INFO_PATH = os.path.join(BASE_DIR, "data", "disease_info.json")

# Load model once at startup
model = tf.keras.models.load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

# Load class names from validation folders alphabetically
if os.path.exists(DATASET_PATH):
    class_names = sorted(
        [name for name in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, name))]
    )
else:
    class_names = []

# Load disease knowledge base
if os.path.exists(DISEASE_INFO_PATH):
    with open(DISEASE_INFO_PATH, "r", encoding="utf-8") as f:
        disease_info_db = json.load(f)
else:
    disease_info_db = {}


def get_disease_info(raw_label):
    info = disease_info_db.get(raw_label)
    if info:
        return info
    return {
        "display_name": format_class_name(raw_label),
        "status": "Healthy" if "healthy" in raw_label.lower() else "Diseased",
        "symptoms": ["Information not available in the knowledge base."],
        "causes": ["Information not available in the knowledge base."],
        "management": ["Consult a local agricultural expert for guidance."],
        "prevention": [],
    }


def format_class_name(class_name):
    """
    Format folder names like Apple___Apple_scab or Tomato___healthy
    into beautiful human-readable titles.
    """
    class_name = class_name.strip("_")
    if "___" in class_name:
        parts = class_name.split("___")
        species = parts[0].replace("_", " ").title()
        disease = parts[1].replace("_", " ").title()
        if disease.lower() == "healthy":
            return f"{species} (Healthy)"
        else:
            return f"{species} - {disease}"
    return class_name.replace("_", " ").title()


def preprocess_image(image_bytes):
    img = tf.keras.utils.load_img(io.BytesIO(image_bytes), target_size=(128, 128))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array


def predict_disease(image_bytes):
    global model, class_names
    if model is None:
        # Try reloading the model in case it was just created
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH)
        else:
            raise FileNotFoundError("Model file 'plant_disease_model.h5' not found. Please train the model first.")
            
    if not class_names and os.path.exists(DATASET_PATH):
        class_names = sorted(
            [name for name in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, name))]
        )

    img_array = preprocess_image(image_bytes)
    prediction = model.predict(img_array)
    predicted_index = int(np.argmax(prediction, axis=-1)[0])
    
    # Safety bounds check
    if predicted_index >= len(class_names):
        predicted_label = f"Unknown Class (Index {predicted_index})"
    else:
        predicted_label = class_names[predicted_index]
        
    confidence = float(np.max(prediction))
    return predicted_label, confidence


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", result=None, llm_status=get_llm_status(), disclaimer=DISCLAIMER)


@app.route("/poster", methods=["GET"])
@app.route("/poster.html", methods=["GET"])
def poster():
    return render_template("poster.html")


def build_prediction_payload(raw_label, confidence, image_data=None):
    info = get_disease_info(raw_label)
    result = {
        "label": info.get("display_name", format_class_name(raw_label)),
        "raw_label": raw_label,
        "confidence": f"{confidence * 100:.2f}%",
        "confidence_value": round(confidence * 100, 2),
        "disease_info": info,
        "disclaimer": DISCLAIMER,
    }
    if image_data:
        result["image_data"] = image_data
    # Generate GenAI/grounded management advice
    context = {
        "label": result["label"],
        "raw_label": raw_label,
        "confidence": result["confidence"],
        "disease_info": info,
    }
    advice_result = generate_management_advice(context)
    result["genai_advice"] = advice_result.get("advice", "")
    result["advice_source"] = advice_result.get("source", "knowledge_base_fallback")
    result["llm_status"] = advice_result.get("llm_status", get_llm_status())
    if advice_result.get("error"):
        result["advice_error"] = advice_result["error"]
    return result


@app.route("/predict", methods=["POST"])
def predict_route():
    if "image" not in request.files:
        return render_template("index.html", result=None, error="Please upload an image file.", llm_status=get_llm_status(), disclaimer=DISCLAIMER)

    file = request.files["image"]
    if file.filename == "":
        return render_template("index.html", result=None, error="No file selected.", llm_status=get_llm_status(), disclaimer=DISCLAIMER)

    image_bytes = file.read()
    try:
        raw_label, confidence = predict_disease(image_bytes)
    except Exception as exc:
        return render_template("index.html", result=None, error=f"Failed to process image: {exc}", llm_status=get_llm_status(), disclaimer=DISCLAIMER)

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    image_data = f"data:{file.content_type};base64,{encoded_image}"
    result = build_prediction_payload(raw_label, confidence, image_data=image_data)
    return render_template("index.html", result=result, image_data=image_data, llm_status=get_llm_status(), disclaimer=DISCLAIMER)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "image" not in request.files:
        return jsonify({"error": "Missing image file."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    image_bytes = file.read()
    try:
        raw_label, confidence = predict_disease(image_bytes)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    return jsonify(build_prediction_payload(raw_label, confidence))


@app.route("/api/sample_images", methods=["GET"])
def get_sample_images():
    """
    Serve a set of 8 distinct, random sample images from validation dataset
    base64 encoded so the frontend gallery can display and test them.
    """
    if not class_names or not os.path.exists(DATASET_PATH):
        return jsonify([])

    # Select 8 random classes
    selected_classes = random.sample(class_names, min(8, len(class_names)))
    samples = []
    
    for cls in selected_classes:
        class_dir = os.path.join(DATASET_PATH, cls)
        if not os.path.exists(class_dir):
            continue
            
        images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not images:
            continue
            
        img_name = random.choice(images)
        img_path = os.path.join(class_dir, img_name)
        
        try:
            with open(img_path, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            samples.append({
                "class": cls,
                "human_label": format_class_name(cls),
                "filename": img_name,
                "image_data": f"data:image/jpeg;base64,{encoded}"
            })
        except Exception:
            continue
            
    return jsonify(samples)


@app.route("/api/predict_sample", methods=["POST"])
def predict_sample():
    """
    Directly run prediction on an existing sample validation image
    already stored in the filesystem.
    """
    data = request.json
    if not data or "class" not in data or "filename" not in data:
        return jsonify({"error": "Missing parameters."}), 400

    cls = data["class"]
    filename = data["filename"]

    # Safe validation of path
    if cls not in class_names:
        return jsonify({"error": "Invalid plant class name."}), 400

    img_path = os.path.join(DATASET_PATH, cls, filename)
    if not os.path.exists(img_path) or ".." in filename or "/" in filename or "\\" in filename:
        return jsonify({"error": "Sample image file not found."}), 400

    try:
        with open(img_path, "rb") as f:
            image_bytes = f.read()

        raw_label, confidence = predict_disease(image_bytes)
        encoded_image = base64.b64encode(image_bytes).decode("utf-8")
        image_data = f"data:image/jpeg;base64,{encoded_image}"
        return jsonify(build_prediction_payload(raw_label, confidence, image_data=image_data))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    history = data.get("history") or []
    context = data.get("context") or {}

    if not message:
        return jsonify({"error": "Message is required."}), 400

    # Enforce context grounding: if client didn't send full context, try to resolve by raw_label
    raw_label = context.get("raw_label")
    if raw_label and "disease_info" not in context:
        info = get_disease_info(raw_label)
        context["disease_info"] = info
        context.setdefault("label", info.get("display_name", format_class_name(raw_label)))
        context.setdefault("confidence", "N/A")

    if not context.get("label"):
        return jsonify({"error": "Prediction context is required. Please run a disease detection first."}), 400

    result = chat_response(message, history, context)
    result["disclaimer"] = DISCLAIMER
    return jsonify(result)


@app.route("/api/llm_status", methods=["GET"])
def api_llm_status():
    return jsonify(get_llm_status())


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
