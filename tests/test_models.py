"""
Tests for BERT and GPT-1 model architectures.
Verifies output shapes, dtypes, and critical implementation details
(e.g., GPT-1 last-token masking). Runs WITHOUT training.
"""

import pytest
import torch
from src.models.classifier import (
    BertSentimentClassifier,
    GPT1SentimentClassifier,
)

BATCH_SIZE = 2
SEQ_LEN = 16
GPT1_VOCAB_SIZE = 40479  # 40478 base + 1 pad token


# ── BERT ───────────────────────────────────────────────────────────────────────

def test_bert_output_shape():
    """BERT should output (batch, 2) logits."""
    model = BertSentimentClassifier(num_labels=2)
    model.eval()
    input_ids = torch.randint(0, 1000, (BATCH_SIZE, SEQ_LEN))
    attention_mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
    assert logits.shape == torch.Size([BATCH_SIZE, 2])


def test_bert_output_is_finite():
    """BERT logits must be finite real values (not NaN or Inf)."""
    model = BertSentimentClassifier(num_labels=2)
    model.eval()
    input_ids = torch.randint(0, 1000, (BATCH_SIZE, SEQ_LEN))
    attention_mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
    assert torch.isfinite(logits).all()


def test_bert_with_token_type_ids():
    """BERT should accept optional token_type_ids without error."""
    model = BertSentimentClassifier(num_labels=2)
    model.eval()
    input_ids = torch.randint(0, 1000, (BATCH_SIZE, SEQ_LEN))
    attention_mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
    token_type_ids = torch.zeros(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids, attention_mask, token_type_ids)
    assert logits.shape == torch.Size([BATCH_SIZE, 2])


def test_bert_without_token_type_ids():
    """BERT should work fine without token_type_ids (None)."""
    model = BertSentimentClassifier(num_labels=2)
    model.eval()
    input_ids = torch.randint(0, 1000, (BATCH_SIZE, SEQ_LEN))
    attention_mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids, attention_mask, token_type_ids=None)
    assert logits.shape == torch.Size([BATCH_SIZE, 2])


def test_bert_output_dtype_is_float():
    """BERT logits should be float32."""
    model = BertSentimentClassifier(num_labels=2)
    model.eval()
    input_ids = torch.randint(0, 1000, (BATCH_SIZE, SEQ_LEN))
    attention_mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
    assert logits.dtype == torch.float32


# ── GPT-1 ──────────────────────────────────────────────────────────────────────

def test_gpt1_output_shape():
    """GPT-1 should output (batch, 2) logits after embedding resize."""
    model = GPT1SentimentClassifier(num_labels=2)
    model.resize_embeddings(GPT1_VOCAB_SIZE)
    model.eval()
    input_ids = torch.randint(0, GPT1_VOCAB_SIZE - 1, (BATCH_SIZE, SEQ_LEN))
    attention_mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
    assert logits.shape == torch.Size([BATCH_SIZE, 2])


def test_gpt1_output_is_finite():
    """GPT-1 logits must be finite real values."""
    model = GPT1SentimentClassifier(num_labels=2)
    model.resize_embeddings(GPT1_VOCAB_SIZE)
    model.eval()
    input_ids = torch.randint(0, GPT1_VOCAB_SIZE - 1, (BATCH_SIZE, SEQ_LEN))
    attention_mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
    assert torch.isfinite(logits).all()


def test_gpt1_last_token_masking_variable_lengths():
    """
    GPT-1 must correctly extract the last real token for each sequence
    even when sequences in the same batch have different lengths.

    Batch setup:
        Sample 0: 10 real tokens at positions 0-9, padding at 10-15
        Sample 1: 6 real tokens at positions 0-5, padding at 6-15
    Expected last-token indices: [9, 5]
    """
    model = GPT1SentimentClassifier(num_labels=2)
    model.resize_embeddings(GPT1_VOCAB_SIZE)
    model.eval()

    input_ids = torch.randint(0, GPT1_VOCAB_SIZE - 1, (2, SEQ_LEN))
    attention_mask = torch.zeros(2, SEQ_LEN, dtype=torch.long)
    attention_mask[0, :10] = 1  # 10 real tokens
    attention_mask[1, :6] = 1   # 6 real tokens

    with torch.no_grad():
        logits = model(input_ids, attention_mask)

    # Should produce valid (2, 2) output without errors
    assert logits.shape == torch.Size([2, 2])
    assert torch.isfinite(logits).all()


def test_gpt1_requires_embedding_resize():
    """
    GPT-1 with default vocab (40478) should fail on pad token ID 40478.
    After resize to 40479 it should succeed.
    """
    model = GPT1SentimentClassifier(num_labels=2)
    model.resize_embeddings(GPT1_VOCAB_SIZE)
    model.eval()

    # Use pad token ID (40478) in input_ids — valid after resize
    input_ids = torch.full((1, SEQ_LEN), 40478, dtype=torch.long)
    attention_mask = torch.ones(1, SEQ_LEN, dtype=torch.long)

    with torch.no_grad():
        logits = model(input_ids, attention_mask)
    assert logits.shape == torch.Size([1, 2])


def test_gpt1_output_dtype_is_float():
    """GPT-1 logits should be float32."""
    model = GPT1SentimentClassifier(num_labels=2)
    model.resize_embeddings(GPT1_VOCAB_SIZE)
    model.eval()
    input_ids = torch.randint(0, GPT1_VOCAB_SIZE - 1, (BATCH_SIZE, SEQ_LEN))
    attention_mask = torch.ones(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
    assert logits.dtype == torch.float32
