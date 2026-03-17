# Project Roadmap: Sentiment Analysis MLOps Pipeline

## Phase 1: Dataset Intelligence & Preparation
**Goal:** Establish a clean data baseline for both models.
- **Dataset:** IMDB Movie Reviews (50,000 samples).
- **Source:** Hugging Face Datasets (`datasets.load_dataset("imdb")`).
- **Labels:** 0 (Negative), 1 (Positive).
- **Splits:**
  - **Train:** 22,500 samples.
  - **Validation:** 2,500 samples (10% of original train).
  - **Test:** 25,000 samples.
- **Step-by-Step:**
  1. Perform EDA to check sequence length distributions.
  2. Clean text (remove HTML tags and extra whitespace).
  3. Tokenize for BERT (Max length 512).
  4. Tokenize for GPT-1 (Ensure padding/truncation strategies are handled).

## Phase 2: Experimental Fine-Tuning (Notebooks)
**Goal:** Prototype model training and verify convergence.
- **BERT Strategy:**
  - Adaptation: Use the hidden state of the `[CLS]` token as the representation of the entire sentence.
  - Metrics: Log Accuracy, Precision, Recall, and F1-score every epoch.
- **GPT-1 Strategy:**
  - Adaptation: GPT-1 is uni-directional. We take the hidden state of the last token to ensure the model has "seen" the whole sequence.
  - Objective: Shift from Causal LM to Sequence Classification.

## Phase 3: Modularization (src/ Layout)
**Goal:** Convert "research code" into "production code."
- **Step 1:** Create `src/data/processor.py` to handle repeatable data pipelines.
- **Step 2:** Modularize the training loop in `src/engine/trainer.py` to support multi-architecture training.
- **Step 3:** Implement `pytest` suites to verify that the model output dimensions match class numbers.

## Phase 4: Deployment & Containerization
**Goal:** Create a portable inference environment.
- **Step 1:** Create a FastAPI wrapper to load the saved `.pt` or `.bin` model weights.
- **Step 2:** Configure `pyproject.toml` with `uv` for ultra-fast dependency resolution.
- **Step 3:** Build a Docker image to encapsulate the environment.

## Phase 5: Model Comparison & Results
| Feature | BERT | GPT-1 |
| :--- | :--- | :--- |
| **Architecture** | Encoder (Bi-directional) | Decoder (Uni-directional) |
| **Training Task** | Masked Language Modeling | Causal Language Modeling |
| **Context** | Sees full sentence at once | Sees tokens from left to right |

### Discussion Analysis
- **Performance:** Why does BERT typically outperform GPT-1 in classification? (Answer: Bi-directional attention allows BERT to understand context from both sides of a word simultaneously).
- **Efficiency:** Comparison of training time and inference latency.
- **Pros/Cons:** BERT's strength in NLU vs. GPT's generative potential.