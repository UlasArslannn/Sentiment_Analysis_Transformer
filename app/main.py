"""
FastAPI inference server for BERT and GPT-1 sentiment classifiers.

Endpoints:
    POST /predict  — Run sentiment inference with either model
    GET  /health   — Health check + loaded model status
"""

import torch
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import BertTokenizer, OpenAIGPTTokenizer

from src.models.classifier import BertSentimentClassifier, GPT1SentimentClassifier
from src.engine.trainer import load_checkpoint
from src.data.processor import clean_text, GPT1_PAD_TOKEN

LABEL_NAMES = {0: "negative", 1: "positive"}
BERT_CHECKPOINT = "checkpoints/bert_best.pt"
GPT1_CHECKPOINT = "checkpoints/gpt1_best.pt"
MAX_LENGTH = 512

# ── Request / Response Schemas ─────────────────────────────────────────────────

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Movie review text")
    model: str = Field(default="bert", description="Model to use: 'bert' or 'gpt1'")


class PredictResponse(BaseModel):
    sentiment: str
    confidence: float
    label: int
    model_used: str


# ── App State ──────────────────────────────────────────────────────────────────

app_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load both models and tokenizers at startup; release at shutdown."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading models on device: {device}")

    # --- BERT ---
    bert_tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    bert_model = BertSentimentClassifier()
    bert_model = load_checkpoint(bert_model, BERT_CHECKPOINT, device)
    bert_model.eval()

    # --- GPT-1 ---
    gpt1_tokenizer = OpenAIGPTTokenizer.from_pretrained("openai-gpt")
    gpt1_tokenizer.add_special_tokens({"pad_token": GPT1_PAD_TOKEN})
    gpt1_model = GPT1SentimentClassifier()
    gpt1_model.resize_embeddings(len(gpt1_tokenizer))
    gpt1_model = load_checkpoint(gpt1_model, GPT1_CHECKPOINT, device)
    gpt1_model.eval()

    app_state.update({
        "bert_model": bert_model,
        "bert_tokenizer": bert_tokenizer,
        "gpt1_model": gpt1_model,
        "gpt1_tokenizer": gpt1_tokenizer,
        "device": device,
    })
    print("Models loaded successfully.")
    yield
    app_state.clear()


# ── FastAPI App ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Sentiment Analysis API",
    description="BERT vs GPT-1 Sentiment Classifier — IMDB fine-tuned",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """
    Run sentiment inference on input text.

    Steps:
        1. Clean HTML from text
        2. Select model and tokenizer based on request.model
        3. Tokenize with padding/truncation to MAX_LENGTH
        4. Run forward pass with torch.no_grad()
        5. Apply softmax, extract predicted class and confidence
    """
    model_key = request.model.lower()
    if model_key not in ("bert", "gpt1"):
        raise HTTPException(status_code=400, detail="model must be 'bert' or 'gpt1'")

    if not app_state:
        raise HTTPException(status_code=503, detail="Models not loaded")

    device = app_state["device"]
    text = clean_text(request.text)

    if model_key == "bert":
        tokenizer = app_state["bert_tokenizer"]
        model = app_state["bert_model"]
        encoding = tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )
        with torch.no_grad():
            logits = model(
                input_ids=encoding["input_ids"].to(device),
                attention_mask=encoding["attention_mask"].to(device),
                token_type_ids=encoding.get("token_type_ids", None),
            )
    else:
        tokenizer = app_state["gpt1_tokenizer"]
        model = app_state["gpt1_model"]
        encoding = tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )
        with torch.no_grad():
            logits = model(
                input_ids=encoding["input_ids"].to(device),
                attention_mask=encoding["attention_mask"].to(device),
            )

    probs = torch.softmax(logits, dim=-1)
    label = int(torch.argmax(probs, dim=-1).item())
    confidence = float(probs[0][label].item())

    return PredictResponse(
        sentiment=LABEL_NAMES[label],
        confidence=round(confidence, 4),
        label=label,
        model_used=model_key,
    )


@app.get("/health")
def health_check() -> dict:
    """Return server status and loaded components."""
    return {
        "status": "ok",
        "models_loaded": [k for k in app_state if k not in ("device",)],
        "device": app_state.get("device", "unknown"),
    }
