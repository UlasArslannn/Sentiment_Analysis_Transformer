# =============================================================================
# Multi-stage Dockerfile: BERT vs GPT-1 Sentiment Analysis API
# =============================================================================
# Stage 1 (builder): Install all runtime dependencies via uv
# Stage 2 (runtime): Lean production image — no build tools, no dev packages
# =============================================================================

# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.10-slim AS builder

WORKDIR /build

# Install uv package manager
RUN pip install --no-cache-dir uv

# Copy only the project manifest to leverage Docker layer caching.
# Dependencies are re-installed only when pyproject.toml changes.
COPY pyproject.toml .

# Install runtime dependencies (no dev extras: pytest, jupyter, etc.)
# --system writes directly to the system Python, avoiding venv overhead
RUN uv pip install --system --no-cache \
    torch \
    transformers \
    datasets \
    evaluate \
    scikit-learn \
    fastapi \
    "uvicorn[standard]" \
    pandas \
    numpy \
    matplotlib \
    seaborn

# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.10-slim AS runtime

WORKDIR /app

# Copy installed Python packages from builder stage
COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source code
COPY src/ ./src/
COPY app/ ./app/

# Copy fine-tuned model checkpoints (generated during training)
# These are the .pt files produced by train_model() in src/engine/trainer.py
COPY checkpoints/ ./checkpoints/

# Create a non-root user for security
RUN useradd -m -u 1001 appuser && chown -R appuser:appuser /app
USER appuser

# Expose FastAPI port
EXPOSE 8000

# HuggingFace base model weights (bert-base-uncased, openai-gpt) are downloaded
# at first inference if not already cached. To pre-cache in CI/CD:
#   RUN python -c "from transformers import BertModel, OpenAIGPTModel; \
#       BertModel.from_pretrained('bert-base-uncased'); \
#       OpenAIGPTModel.from_pretrained('openai-gpt')"

# Run uvicorn server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
