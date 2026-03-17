"""
Data loading, cleaning, and tokenization pipeline for IMDB sentiment analysis.
Supports both BERT (WordPiece) and GPT-1 (BPE) tokenization strategies.
"""

import re
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, OpenAIGPTTokenizer
from typing import Tuple, Optional

LABEL_MAP = {"negative": 0, "positive": 1}
GPT1_PAD_TOKEN = "<|endoftext|>"


def clean_text(text: str) -> str:
    """Remove HTML tags and normalize whitespace."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class IMDBDataset(Dataset):
    """PyTorch Dataset wrapping tokenized IMDB samples."""

    def __init__(self, encodings: dict, labels: list):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {key: val[idx].clone().detach() for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_imdb_data(
    csv_path: Optional[str] = None,
    use_hf: bool = True,
) -> Tuple[list, list, list, list, list, list]:
    """
    Load IMDB data and return train/val/test splits.

    Split: 22,500 train / 2,500 val / 25,000 test

    Args:
        csv_path: Path to local IMDB CSV file (columns: 'review', 'sentiment')
        use_hf: If True, load from HuggingFace datasets library

    Returns:
        (train_texts, train_labels, val_texts, val_labels, test_texts, test_labels)
    """
    if use_hf:
        from datasets import load_dataset
        dataset = load_dataset("imdb")
        train_data = dataset["train"]
        test_data = dataset["test"]

        train_texts = [clean_text(t) for t in train_data["text"]]
        train_labels = list(train_data["label"])
        test_texts = [clean_text(t) for t in test_data["text"]]
        test_labels = list(test_data["label"])
    else:
        if csv_path is None:
            raise ValueError("csv_path must be provided when use_hf=False")
        df = pd.read_csv(csv_path)
        df["review"] = df["review"].apply(clean_text)
        df["label"] = df["sentiment"].map(LABEL_MAP)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        train_df = df.iloc[:25000]
        test_df = df.iloc[25000:]
        train_texts = train_df["review"].tolist()
        train_labels = train_df["label"].tolist()
        test_texts = test_df["review"].tolist()
        test_labels = test_df["label"].tolist()

    # Split train into train/val (90/10)
    val_size = 2500
    val_texts = train_texts[-val_size:]
    val_labels = train_labels[-val_size:]
    train_texts = train_texts[:-val_size]
    train_labels = train_labels[:-val_size]

    print(f"Train: {len(train_texts)} | Val: {len(val_texts)} | Test: {len(test_texts)}")
    return train_texts, train_labels, val_texts, val_labels, test_texts, test_labels


def get_bert_dataloaders(
    train_texts: list,
    train_labels: list,
    val_texts: list,
    val_labels: list,
    test_texts: list,
    test_labels: list,
    batch_size: int = 16,
    max_length: int = 512,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Tokenize with BERT WordPiece tokenizer and return DataLoaders.

    Automatically adds [CLS] at position 0 and [SEP] at end.
    """
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    def tokenize(texts: list) -> dict:
        return tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    train_enc = tokenize(train_texts)
    val_enc = tokenize(val_texts)
    test_enc = tokenize(test_texts)

    train_loader = DataLoader(
        IMDBDataset(train_enc, train_labels), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        IMDBDataset(val_enc, val_labels), batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        IMDBDataset(test_enc, test_labels), batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, test_loader


def get_gpt1_dataloaders(
    train_texts: list,
    train_labels: list,
    val_texts: list,
    val_labels: list,
    test_texts: list,
    test_labels: list,
    batch_size: int = 16,
    max_length: int = 512,
) -> Tuple[DataLoader, DataLoader, DataLoader, "OpenAIGPTTokenizer"]:
    """
    Tokenize with GPT-1 BPE tokenizer and return DataLoaders + tokenizer.

    IMPORTANT: GPT-1 has no default pad token. We add <|endoftext|> as pad.
    The tokenizer is returned so callers can call model.resize_embeddings(len(tokenizer)).

    Returns:
        (train_loader, val_loader, test_loader, tokenizer)
    """
    tokenizer = OpenAIGPTTokenizer.from_pretrained("openai-gpt")
    tokenizer.add_special_tokens({"pad_token": GPT1_PAD_TOKEN})
    # Vocab grows from 40478 to 40479 after adding pad token

    def tokenize(texts: list) -> dict:
        return tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    train_enc = tokenize(train_texts)
    val_enc = tokenize(val_texts)
    test_enc = tokenize(test_texts)

    train_loader = DataLoader(
        IMDBDataset(train_enc, train_labels), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        IMDBDataset(val_enc, val_labels), batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        IMDBDataset(test_enc, test_labels), batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, test_loader, tokenizer
