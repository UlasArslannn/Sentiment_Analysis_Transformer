# Technical Specification: LLM Sentiment Analysis Benchmark (BERT vs. GPT-1)

## 1. Project Objective
Implement a professional comparative study between **BERT (Encoder-only)** and **GPT-1 (Decoder-only)** for sentiment classification using the **IMDB Reviews** dataset. The project must transition from experimental notebooks to a modular, Dockerized production architecture.

## 2. Technical Stack & Constraints
- **Language:** Python 3.10+
- **Package Manager:** `uv` (must generate a `pyproject.toml`)
- **Core Libraries:** `torch`, `transformers`, `datasets`, `evaluate`, `scikit-learn`
- **API Framework:** `fastapi` with `uvicorn`
- **Containerization:** Docker (multi-stage build preferred)

## 3. Implementation Requirements

### Part A: Dataset & Preprocessing
- Load `imdb` dataset via Hugging Face `datasets`.
- Split: 25k Train (with 10% for Val) and 25k Test.
- Create two distinct tokenization pipelines:
  1. **BERT:** WordPiece tokenization, handling `[CLS]` and `[SEP]` tokens.
  2. **GPT-1:** Byte-Pair Encoding (BPE), adding a special `<|endoftext|>` padding token as GPT-1 lacks a default pad token.

### Part B: Model Architectures
- **BERT:** Use `bert-base-uncased`. Implement a classification head on the `[CLS]` token.
- **GPT-1:** Use `openai-gpt`. Implement a classification head on the **last** token of the sequence.
- **Config:** AdamW optimizer, Learning Rate: 2e-5, Batch Size: 16, Epochs: 3.

### Part C: MLOps Structure
Generate the following file structure:
- `notebooks/`: `01_eda_data_prep.ipynb`, `02_bert_finetuning.ipynb`, `03_gpt1_finetuning.ipynb`.
- `src/`:
    - `data/`: `processor.py` (Loading and Tokenization).
    - `models/`: `classifier.py` (Model definitions).
    - `engine/`: `trainer.py` (Train/Eval loops) and `evaluator.py` (Metrics: Acc, Prec, Rec, F1).
- `app/`: `main.py` (FastAPI for inference).
- `tests/`: `test_data.py`, `test_models.py` (using `pytest`).

## 4. Expected Output
1. Full Python scripts for the modular `src/` directory.
2. A `pyproject.toml` using `uv` standards.
3. A `Dockerfile` to serve the best-performing model via FastAPI.