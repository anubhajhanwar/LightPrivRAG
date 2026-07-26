"""

LightPrivRAG — Embedding Generation Module
Module  : Sentence Transformer Embeddings
Model   : all-MiniLM-L6-v2 (384 dim)
Scale   : 100,000 documents

"""
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import time

def generate_embeddings(save_path="embeddings",
                        batch_size=64):
    print("="*50)
    print("EMBEDDING GENERATION")
    print("="*50)

    # Load documents
    documents = np.load("data/documents.npy",
                        allow_pickle=True)
    print(f"✅ Documents loaded : {len(documents)}")

    # Load model
    print(f"\nLoading model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print(f"✅ Model loaded     : all-MiniLM-L6-v2")
    print(f"✅ Embedding dim    : 384")
    print(f"✅ Batch size       : {batch_size}")
    print(f"✅ Total documents  : {len(documents)}")

    # Generate embeddings
    print(f"\nGenerating embeddings...")
    print(f"Estimated time: ~40-60 min on M5 CPU")
    start = time.time()

    embeddings = model.encode(
        list(documents),
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    elapsed = time.time() - start

    print(f"\n✅ Embeddings shape : {embeddings.shape}")
    print(f"✅ Time taken       : {elapsed:.2f}s")
    print(f"✅ Time per doc     : {elapsed/len(documents)*1000:.2f}ms")

    # Save
    os.makedirs(save_path, exist_ok=True)
    np.save(f"{save_path}/doc_embeddings.npy", embeddings)
    print(f"✅ Saved to         : {save_path}/doc_embeddings.npy")
    print("="*50)

    return embeddings


if __name__ == "__main__":
    generate_embeddings(batch_size=64)
    print("\n✅ Embedding module complete!")