#!/usr/bin/env python3
import json
import argparse
import numpy as np
from embeddings import Embeddings
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


def load_sentences(jsonl_path):
    sentences = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if "sentence" in data:
                sentences.append(data["sentence"])
            elif "text" in data:
                sentences.append(data["text"])
            else:
                sentences.append(list(data.values())[0])
    return sentences


def generate_embeddings(sentences):
    embeddings_list = []
    for i, sentence in enumerate(sentences):
        preview = sentence[:50] + "..." if len(sentence) > 50 else sentence
        print(f"Processing sentence {i + 1}/{len(sentences)}: {preview}")
        emb = Embeddings(sentence)
        embedding = emb.create_embeddings()
        embeddings_list.append(embedding)
    return np.array(embeddings_list)


def visualize_embeddings(embeddings, sentences, method="pca"):
    if method == "pca":
        reducer = PCA(n_components=2, random_state=42)
        reduced = reducer.fit_transform(embeddings)
        title = "PCA Visualization of Sentence Embeddings"
    else:
        perplexity = min(30, len(embeddings) - 1)
        reducer = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        reduced = reducer.fit_transform(embeddings)
        title = "t-SNE Visualization of Sentence Embeddings"

    plt.figure(figsize=(12, 10))
    plt.scatter(reduced[:, 0], reduced[:, 1], alpha=0.6, s=50)
    for i, sentence in enumerate(sentences):
        plt.annotate(
            sentence[:30] + "..." if len(sentence) > 30 else sentence,
            (reduced[i, 0], reduced[i, 1]),
            fontsize=8,
            alpha=0.7,
        )
    plt.title(title, fontsize=14, fontweight="bold")
    plt.xlabel("Component 1", fontsize=12)
    plt.ylabel("Component 2", fontsize=12)
    plt.tight_layout()
    plt.savefig("embeddings_visualization.png", dpi=150, bbox_inches="tight")
    print("Visualization saved to embeddings_visualization.png")
    plt.show()


def main():
    desc = "Generate embeddings for sentences in a JSONL file and visualize them"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument(
        "jsonl_path", type=str, help="Path to JSONL file containing sentences"
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["pca", "tsne"],
        default="pca",
        help="Dimensionality reduction method (default: pca)",
    )
    args = parser.parse_args()

    print(f"Loading sentences from {args.jsonl_path}...")
    sentences = load_sentences(args.jsonl_path)
    print(f"Loaded {len(sentences)} sentences")

    print("\nGenerating embeddings...")
    embeddings = generate_embeddings(sentences)
    print(f"Generated embeddings of shape {embeddings.shape}")

    print("\nCreating visualization...")
    visualize_embeddings(embeddings, sentences, method=args.method)


if __name__ == "__main__":
    main()
