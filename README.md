# AI-Assisted Plant Disease Detection System

Flask-based plant disease detection project aligned with the provided SRS. It uses a CNN (TensorFlow/Keras) for leaf disease classification, provides disease knowledge (symptoms, causes, management), and includes GenAI-powered management guidance + chatbot support.

## Features (SRS-aligned)

- **Image-based disease detection**: Upload a leaf image and get CNN prediction.
- **Prediction + confidence**: Shows predicted class and confidence score.
- **Disease management assistance**: Shows symptoms, possible causes, and suggested management measures from a curated knowledge base.
- **GenAI-powered management guidance**: Uses configured LLM to generate contextual advice grounded in CNN prediction + disease knowledge. Falls back to knowledge base when LLM is not configured.
- **Conversational chatbot**: Ask follow-up questions about the detected disease; responses use prediction context and safeguards.
- **Model evaluation**: `evaluate_model.py` generates accuracy, classification report, and confusion matrix using Scikit-learn/Matplotlib.

## Project structure

```text
app.py                  # Flask app, APIs, prediction, GenAI/chat endpoints
llm_service.py          # LLM provider integration + grounded fallback
disease_info.json       # in data/ - disease knowledge base (38 classes)
plant_disease_model.h5  # trained CNN model
train.py                # training script
evaluate_model.py       # sklearn/matplotlib evaluation
predict.py              # CLI prediction
templates/index.html    # web UI
static/css/style.css    # UI styles
project/PlantVillage/   # dataset (train/val)
requirements.txt
.env.example
```

## Setup

1. **Create/activate Python environment** (Python 3.10+ recommended).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure GenAI (optional but recommended for full GenAI mode)**:
   - Copy `.env.example` to `.env`
   - Set `LLM_PROVIDER` to `openai`, `gemini`, or `ollama`
   - Fill the required API key/model settings.

   If no LLM is configured, the app still works using **knowledge-base fallback mode**.

## Run

```bash
python app.py
```

Open: `http://localhost:5000`

## API endpoints

- `POST /api/predict` - multipart form field `image`; returns prediction, confidence, disease info, GenAI advice.
- `POST /api/predict_sample` - JSON `{class, filename}` for validation sample prediction.
- `POST /api/chat` - JSON `{message, history, context}`; returns grounded chatbot reply.
- `GET /api/llm_status` - LLM configuration/fallback status.
- `GET /api/sample_images` - random validation sample images.

## Evaluation (SRS)

```bash
python evaluate_model.py
```

Outputs to `evaluation/`:
- `classification_report.txt`
- `confusion_matrix.png`
- `evaluation_summary.json`

## Safety disclaimer

This application is a **decision-support tool**. Predictions and AI-generated advice should be confirmed with an agricultural expert before taking action.