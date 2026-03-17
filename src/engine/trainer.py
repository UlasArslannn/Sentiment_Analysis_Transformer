"""
Training and evaluation loops for BERT and GPT-1 sentiment classifiers.
"""

import os
import torch
import torch.nn as nn
import numpy as np
from torch.optim import AdamW
from torch.utils.data import DataLoader
from typing import Literal, Tuple
from tqdm.auto import tqdm

from src.engine.evaluator import compute_metrics, format_metrics_table

CHECKPOINT_DIR = "checkpoints"


def _forward_pass(
    model: nn.Module,
    batch: dict,
    device: str,
    model_type: Literal["bert", "gpt1"],
) -> torch.Tensor:
    """Run a forward pass, routing to the correct model signature."""
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    if model_type == "bert":
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)
        return model(input_ids, attention_mask, token_type_ids)
    else:
        return model(input_ids, attention_mask)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.CrossEntropyLoss,
    device: str,
    model_type: Literal["bert", "gpt1"],
) -> float:
    """
    Run one training epoch.

    Returns:
        avg_loss: mean cross-entropy loss over all batches
    """
    model.train()
    total_loss = 0.0

    pbar = tqdm(loader, desc="  Train", unit="batch", leave=False, dynamic_ncols=True)
    for batch in pbar:
        optimizer.zero_grad()
        labels = batch["labels"].to(device)
        logits = _forward_pass(model, batch, device, model_type)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: str,
    model_type: Literal["bert", "gpt1"],
) -> Tuple[float, dict, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run evaluation without gradient tracking.

    Returns:
        (avg_loss, metrics_dict, all_predictions, all_labels, all_probabilities)
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        pbar = tqdm(loader, desc="  Eval ", unit="batch", leave=False, dynamic_ncols=True)
        for batch in pbar:
            labels = batch["labels"].to(device)
            logits = _forward_pass(model, batch, device, model_type)
            loss = criterion(logits, labels)
            total_loss += loss.item()

            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # prob of positive class
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    metrics = compute_metrics(all_preds, all_labels, probabilities=all_probs)
    avg_loss = total_loss / len(loader)

    return avg_loss, metrics, all_preds, all_labels, all_probs


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_type: Literal["bert", "gpt1"],
    epochs: int = 3,
    lr: float = 2e-5,
    device: str = "cpu",
    checkpoint_name: str = "best_model",
) -> dict:
    """
    Full training loop with validation and best-model checkpointing.

    Saves the model with the best validation F1 score.

    Returns:
        history: dict with per-epoch lists of train_loss, val_loss, and val metrics
    """
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{checkpoint_name}.pt")

    optimizer = AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "val_auc": [],
    }

    best_val_f1 = 0.0

    epoch_pbar = tqdm(range(1, epochs + 1), desc="Epochs", unit="epoch", dynamic_ncols=True)
    for epoch in epoch_pbar:
        epoch_pbar.set_description(f"Epoch {epoch}/{epochs}")

        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, model_type)
        val_loss, val_metrics, _, _, _ = evaluate_epoch(
            model, val_loader, criterion, device, model_type
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_metrics["accuracy"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auc"].append(val_metrics.get("auc", 0.0))

        epoch_pbar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            val_acc=f"{val_metrics['accuracy']:.4f}",
            val_f1=f"{val_metrics['f1']:.4f}",
        )
        tqdm.write(
            f"  Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"Val F1: {val_metrics['f1']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save(model.state_dict(), checkpoint_path)
            tqdm.write(f"  ✓ Saved best model (val_f1={best_val_f1:.4f}) → {checkpoint_path}")

    tqdm.write(f"\nTraining complete. Best Val F1: {best_val_f1:.4f}")
    return history


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: str = "cpu",
) -> nn.Module:
    """Load a saved state_dict into model and return it."""
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    return model
