"""
Model definitions for BERT and GPT-1 sentiment classifiers.

BERT: Classification head on [CLS] token (index 0) — bidirectional encoder.
GPT-1: Classification head on last real token — unidirectional decoder.
"""

import torch
import torch.nn as nn
from transformers import BertModel, OpenAIGPTModel
from typing import Optional


class BertSentimentClassifier(nn.Module):
    """
    BERT fine-tuning wrapper for binary sentiment classification.

    Architecture:
        bert-base-uncased → [CLS] hidden state (dim=768) → Dropout → Linear(768, num_labels)
    """

    def __init__(self, num_labels: int = 2, dropout_prob: float = 0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len)
            token_type_ids: (batch, seq_len), optional — all zeros for single-sentence

        Returns:
            logits: (batch, num_labels) — raw (pre-softmax) class scores
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # Use raw [CLS] hidden state at position 0, not pooler_output
        cls_output = outputs.last_hidden_state[:, 0, :]  # (batch, 768)
        cls_output = self.dropout(cls_output)
        return self.classifier(cls_output)


class GPT1SentimentClassifier(nn.Module):
    """
    GPT-1 fine-tuning wrapper for binary sentiment classification.

    Architecture:
        openai-gpt → last real token hidden state (dim=768) → Dropout → Linear(768, num_labels)

    The last real token is found via attention_mask: sum(mask, dim=1) - 1
    This correctly handles variable-length padded sequences in a batch.
    """

    def __init__(self, num_labels: int = 2, dropout_prob: float = 0.3):
        super().__init__()
        self.gpt = OpenAIGPTModel.from_pretrained("openai-gpt")
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(self.gpt.config.n_embd, num_labels)

    def resize_embeddings(self, new_vocab_size: int) -> None:
        """Must be called after adding pad token to the tokenizer."""
        self.gpt.resize_token_embeddings(new_vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            input_ids: (batch, seq_len)
            attention_mask: (batch, seq_len) — 1 for real tokens, 0 for padding

        Returns:
            logits: (batch, num_labels) — raw (pre-softmax) class scores
        """
        outputs = self.gpt(input_ids=input_ids, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, 768)

        # Find the 0-based index of the last real (non-padding) token per sample
        # attention_mask.sum(dim=1) = number of real tokens; subtract 1 for 0-based index
        sequence_lengths = attention_mask.sum(dim=1) - 1  # (batch,)

        batch_size = input_ids.shape[0]
        last_token_hidden = hidden_states[
            torch.arange(batch_size, device=input_ids.device),
            sequence_lengths,
        ]  # (batch, 768)

        last_token_hidden = self.dropout(last_token_hidden)
        return self.classifier(last_token_hidden)


def get_bert_model(device: str = "cpu") -> BertSentimentClassifier:
    """Instantiate BERT classifier and move to device."""
    model = BertSentimentClassifier()
    return model.to(device)


def get_gpt1_model(
    tokenizer_vocab_size: int,
    device: str = "cpu",
) -> GPT1SentimentClassifier:
    """
    Instantiate GPT-1 classifier, resize embeddings, and move to device.

    Args:
        tokenizer_vocab_size: len(tokenizer) AFTER adding the pad token.
                              Typically 40479 (40478 base + 1 pad token).
    """
    model = GPT1SentimentClassifier()
    model.resize_embeddings(tokenizer_vocab_size)
    return model.to(device)
