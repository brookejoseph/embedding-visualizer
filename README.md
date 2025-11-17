# Sentence Embeddings with Custom Transformer

A Python project that generates sentence embeddings using a custom Transformer encoder architecture and visualizes them using dimensionality reduction techniques (PCA or t-SNE).

## Overview

This project implements a custom embedding space using a Transformer encoder to convert sentences into dense vector representations. The embeddings can then be visualized in 2D space to understand semantic relationships between sentences.

## Features

- **Custom Transformer Encoder**: Built with PyTorch, featuring:
  - Embedding layer with learnable positional encodings
  - Multi-head attention mechanism (8 heads)
  - 4 transformer encoder layers
  - Layer normalization
  - Mean pooling for sentence-level embeddings

- **Visualization**: Generate 2D visualizations of sentence embeddings using:
  - PCA (Principal Component Analysis)
  - t-SNE (t-Distributed Stochastic Neighbor Embedding)


## Visualization

![Embeddings Visualization](embeddings_visualization.png)

The visualization above shows how different sentences are positioned in the embedding space after dimensionality reduction. Sentences with similar meanings tend to cluster together.

