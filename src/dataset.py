"""

LightPrivRAG — Dataset Loading Module
Module  : MS MARCO Dataset Loading
Scale   : 100,000 documents + 1,000 queries

"""
from datasets import load_dataset
import numpy as np
import os
import time

def load_msmarco(num_docs=100000, num_queries=1000,
                 save_path="data"):
    print("="*50)
    print("MS MARCO DATASET LOADING")
    print("="*50)
    print(f"Target documents : {num_docs}")
    print(f"Target queries   : {num_queries}")
    print(f"Save path        : {save_path}/")
    print("-"*50)

    start = time.time()

    # Load dataset from HuggingFace
    print("\nConnecting to HuggingFace...")
    dataset = load_dataset(
        "microsoft/ms_marco",
        "v2.1",
        split="train"
    )
    print(f"✅ Dataset connected!")

    # Extract documents
    print(f"\nExtracting {num_docs} documents...")
    documents = []
    for item in dataset:
        if len(documents) >= num_docs:
            break
        for passage in item['passages']['passage_text']:
            documents.append(passage)
            if len(documents) >= num_docs:
                break

    # Extract queries + answers
    print(f"Extracting {num_queries} queries...")
    query_list, answers_list = [], []
    for item in dataset:
        if len(query_list) >= num_queries:
            break
        query_list.append(item['query'])
        answers_list.append(item['answers'])

    elapsed = time.time() - start

    print(f"\n✅ Documents loaded  : {len(documents)}")
    print(f"✅ Queries loaded    : {len(query_list)}")
    print(f"✅ Time taken        : {elapsed:.2f}s")
    print(f"✅ Sample doc        : {documents[0][:80]}...")
    print(f"✅ Sample query      : {query_list[0]}")

    # Save to disk
    os.makedirs(save_path, exist_ok=True)
    np.save(f"{save_path}/documents.npy",
            np.array(documents, dtype=object))
    np.save(f"{save_path}/queries.npy",
            np.array(query_list, dtype=object))
    np.save(f"{save_path}/answers.npy",
            np.array(answers_list, dtype=object))

    print(f"\n✅ All data saved to {save_path}/")
    print(f"   documents.npy : {len(documents)} passages")
    print(f"   queries.npy   : {len(query_list)} queries")
    print(f"   answers.npy   : {len(answers_list)} answers")
    print("="*50)

    return documents, query_list, answers_list


if __name__ == "__main__":
    docs, queries, answers = load_msmarco(
        num_docs=100000,
        num_queries=1000,
        save_path="data"
    )
    print("\n✅ Dataset module complete!")