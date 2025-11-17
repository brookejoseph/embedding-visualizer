# this file coverts a sentence to an embedding, but me generating my own embedding space.
import json
import nltk
import numpy as np
import torch
import torch.nn as nn

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
from nltk.tokenize import word_tokenize

with open("vocab.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

vocab_size = len(vocab)
embedding_diemension = 256
max_seq_length = 128
num_heads = 8
num_layers = 4
ff_dim = 1024


class TransformerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_diemension)
        self.pos_encoding = nn.Parameter(
            torch.randn(max_seq_length, embedding_diemension)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_diemension,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(embedding_diemension)

    def forward(self, token_ids, mask=None):
        seq_len = token_ids.size(1)
        embeddings = self.embedding(token_ids)
        embeddings = embeddings + self.pos_encoding[:seq_len, :].unsqueeze(0)
        if mask is not None:
            mask = mask == 0
        else:
            mask = None
        output = self.transformer(embeddings, src_key_padding_mask=mask)
        output = self.layer_norm(output)
        sentence_embedding = output.mean(dim=1)
        return sentence_embedding


transformer_model = TransformerEncoder()
transformer_model.eval()


class Embeddings:
    def __init__(self, sentence: str) -> None:
        self.sentence = sentence
        self.tokens = self.tokensize()

    def tokensize(self):
        sentence = (self.sentence).lower()
        return word_tokenize(sentence)

    def create_embeddings(self):
        token_indices = []
        for token in self.tokens:
            if token in vocab:
                token_indices.append(vocab[token])
            else:
                token_indices.append(0)

        if len(token_indices) == 0:
            return np.zeros(embedding_diemension)

        token_indices = token_indices[:max_seq_length]
        while len(token_indices) < max_seq_length:
            token_indices.append(0)

        token_tensor = torch.tensor([token_indices], dtype=torch.long)
        with torch.no_grad():
            sentence_embedding = transformer_model(token_tensor)
            sentence_embedding = sentence_embedding.squeeze(0).numpy()

        return sentence_embedding
