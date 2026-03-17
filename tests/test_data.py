"""
Tests for data loading, cleaning, and tokenization pipelines.
These tests run WITHOUT training — they only verify shapes and types.
"""

import pytest
import torch
from src.data.processor import (
    clean_text,
    IMDBDataset,
    get_bert_dataloaders,
    get_gpt1_dataloaders,
    LABEL_MAP,
    GPT1_PAD_TOKEN,
)

SAMPLE_TEXTS = [
    "This movie was absolutely fantastic! I loved every second.",
    "Terrible film, a complete waste of time and money.<br />Do not watch.",
    "Average movie, nothing special here. It was okay I guess.",
]
SAMPLE_LABELS = [1, 0, 0]


# ── Text Cleaning ──────────────────────────────────────────────────────────────

def test_clean_text_removes_html_br_tag():
    raw = "Great film!<br />Really enjoyed it."
    cleaned = clean_text(raw)
    assert "<br />" not in cleaned
    assert "Great film!" in cleaned


def test_clean_text_removes_generic_html():
    raw = "<i>Amazing</i> acting and <b>great</b> story."
    cleaned = clean_text(raw)
    assert "<i>" not in cleaned
    assert "<b>" not in cleaned
    assert "Amazing" in cleaned
    assert "great" in cleaned


def test_clean_text_normalizes_whitespace():
    raw = "too   many    spaces\n\nand newlines"
    cleaned = clean_text(raw)
    assert "  " not in cleaned
    assert "\n" not in cleaned


def test_clean_text_strips_leading_trailing():
    raw = "   hello world   "
    assert clean_text(raw) == "hello world"


# ── IMDBDataset ────────────────────────────────────────────────────────────────

def test_imdb_dataset_length():
    encodings = {
        "input_ids": torch.ones(3, 10, dtype=torch.long),
        "attention_mask": torch.ones(3, 10, dtype=torch.long),
    }
    dataset = IMDBDataset(encodings, SAMPLE_LABELS)
    assert len(dataset) == 3


def test_imdb_dataset_item_is_tensor():
    encodings = {
        "input_ids": torch.ones(3, 10, dtype=torch.long),
        "attention_mask": torch.ones(3, 10, dtype=torch.long),
    }
    dataset = IMDBDataset(encodings, SAMPLE_LABELS)
    item = dataset[0]
    assert isinstance(item["input_ids"], torch.Tensor)
    assert isinstance(item["attention_mask"], torch.Tensor)
    assert isinstance(item["labels"], torch.Tensor)


def test_imdb_dataset_label_values():
    encodings = {
        "input_ids": torch.ones(3, 10, dtype=torch.long),
        "attention_mask": torch.ones(3, 10, dtype=torch.long),
    }
    dataset = IMDBDataset(encodings, SAMPLE_LABELS)
    assert dataset[0]["labels"].item() == 1
    assert dataset[1]["labels"].item() == 0


# ── BERT DataLoader ────────────────────────────────────────────────────────────

def test_bert_dataloader_output_shapes():
    """Verify BERT tokenization produces correct tensor shapes."""
    train_l, val_l, test_l = get_bert_dataloaders(
        SAMPLE_TEXTS, SAMPLE_LABELS,
        SAMPLE_TEXTS, SAMPLE_LABELS,
        SAMPLE_TEXTS, SAMPLE_LABELS,
        batch_size=2,
        max_length=32,
    )
    batch = next(iter(train_l))
    assert batch["input_ids"].shape[1] == 32
    assert batch["attention_mask"].shape[1] == 32
    assert batch["labels"].dtype == torch.long


def test_bert_dataloader_has_cls_token():
    """BERT input_ids should start with [CLS] token ID (101)."""
    train_l, _, _ = get_bert_dataloaders(
        SAMPLE_TEXTS, SAMPLE_LABELS,
        SAMPLE_TEXTS, SAMPLE_LABELS,
        SAMPLE_TEXTS, SAMPLE_LABELS,
        batch_size=3,
        max_length=64,
    )
    batch = next(iter(train_l))
    # [CLS] token ID for bert-base-uncased is 101
    assert (batch["input_ids"][:, 0] == 101).all()


# ── GPT-1 DataLoader ───────────────────────────────────────────────────────────

def test_gpt1_dataloader_output_shapes():
    """Verify GPT-1 tokenization produces correct tensor shapes."""
    train_l, val_l, test_l, tokenizer = get_gpt1_dataloaders(
        SAMPLE_TEXTS, SAMPLE_LABELS,
        SAMPLE_TEXTS, SAMPLE_LABELS,
        SAMPLE_TEXTS, SAMPLE_LABELS,
        batch_size=2,
        max_length=32,
    )
    batch = next(iter(train_l))
    assert batch["input_ids"].shape[1] == 32
    assert batch["attention_mask"].shape[1] == 32
    assert batch["labels"].dtype == torch.long


def test_gpt1_tokenizer_has_pad_token():
    """GPT-1 tokenizer must have a pad token after setup."""
    _, _, _, tokenizer = get_gpt1_dataloaders(
        SAMPLE_TEXTS, SAMPLE_LABELS,
        SAMPLE_TEXTS, SAMPLE_LABELS,
        SAMPLE_TEXTS, SAMPLE_LABELS,
        batch_size=2,
        max_length=32,
    )
    assert tokenizer.pad_token is not None
    assert tokenizer.pad_token == GPT1_PAD_TOKEN


def test_gpt1_vocab_size_after_pad_token():
    """Vocab size should be 40479 after adding pad token (base 40478 + 1)."""
    _, _, _, tokenizer = get_gpt1_dataloaders(
        SAMPLE_TEXTS, SAMPLE_LABELS,
        SAMPLE_TEXTS, SAMPLE_LABELS,
        SAMPLE_TEXTS, SAMPLE_LABELS,
        batch_size=2,
        max_length=32,
    )
    assert len(tokenizer) == 40479


# ── Label Map ──────────────────────────────────────────────────────────────────

def test_label_map_negative_is_zero():
    assert LABEL_MAP["negative"] == 0


def test_label_map_positive_is_one():
    assert LABEL_MAP["positive"] == 1
