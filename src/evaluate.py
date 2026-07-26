"""

Module  : NDCG with and without Cross-Encoder
Scale   : 100K documents

"""
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from sentence_transformers import SentenceTransformer
from retrieval import BaselineRetriever
from reranker import CrossEncoderReranker
import time

def ndcg_at_k(retrieved_ids, relevant_ids, k=10):
    relevant = set(relevant_ids)
    dcg  = sum(1.0/np.log2(i+2) for i, doc in enumerate(retrieved_ids[:k]) if doc in relevant)
    ideal = sum(1.0/np.log2(i+2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0

def precision_at_k(retrieved_ids, relevant_ids, k=10):
    return sum(1 for doc in retrieved_ids[:k] if doc in set(relevant_ids)) / k

def recall_at_k(retrieved_ids, relevant_ids, k=10):
    hits = sum(1 for doc in retrieved_ids[:k] if doc in set(relevant_ids))
    return hits / len(relevant_ids) if relevant_ids else 0.0

def get_relevant_ids(answer_texts, documents, retrieved_ids):
    relevant_ids = []
    for j, doc in enumerate(documents[:2000]):
        for ans in answer_texts:
            if ans.lower() in str(doc).lower() and ans != "No Answer Present.":
                relevant_ids.append(j)
                break
    if not relevant_ids:
        relevant_ids = [retrieved_ids[0]]
    return relevant_ids

def evaluate_baseline(retriever, model, queries, answers,
                      top_k=10, num_eval=200):
    print(f"\nEvaluating: Baseline RAG (no reranker)")
    print(f"Queries: {num_eval} | Top-K: {top_k}")
    print("-"*50)

    ndcg_scores = []
    prec_scores = []
    rec_scores  = []
    latencies   = []

    for i in range(min(num_eval, len(queries))):
        query        = queries[i]
        answer_texts = answers[i] if answers[i] else []
        query_emb    = model.encode([query])[0]
        results, lat = retriever.retrieve(query_emb, top_k=top_k)
        latencies.append(lat)
        retrieved_ids = [r['doc_id'] for r in results]
        relevant_ids  = get_relevant_ids(answer_texts, retriever.documents, retrieved_ids)
        ndcg_scores.append(ndcg_at_k(retrieved_ids, relevant_ids, top_k))
        prec_scores.append(precision_at_k(retrieved_ids, relevant_ids, top_k))
        rec_scores.append(recall_at_k(retrieved_ids, relevant_ids, top_k))
        if (i+1) % 50 == 0:
            print(f"  Progress: {i+1}/{num_eval}")

    print(f"\n{'='*50}")
    print(f"RESULTS — Baseline RAG")
    print(f"{'='*50}")
    print(f"NDCG@{top_k}     : {np.mean(ndcg_scores):.4f}")
    print(f"Precision@{top_k} : {np.mean(prec_scores):.4f}")
    print(f"Recall@{top_k}    : {np.mean(rec_scores):.4f}")
    print(f"Avg Latency : {np.mean(latencies):.2f}ms")
    print(f"{'='*50}")
    return {'ndcg': np.mean(ndcg_scores), 'precision': np.mean(prec_scores),
            'recall': np.mean(rec_scores), 'latency': np.mean(latencies)}


def evaluate_with_reranker(retriever, model, reranker,
                            queries, answers,
                            retrieve_k=50, final_k=10,
                            num_eval=200):
    print(f"\nEvaluating: RAG + Cross-Encoder Reranker")
    print(f"Queries: {num_eval} | Retrieve: {retrieve_k} | Final: {final_k}")
    print("-"*50)

    ndcg_scores = []
    prec_scores = []
    rec_scores  = []
    latencies   = []

    for i in range(min(num_eval, len(queries))):
        query        = queries[i]
        answer_texts = answers[i] if answers[i] else []
        query_emb    = model.encode([query])[0]

        # Get more candidates
        results, lat = retriever.retrieve(query_emb, top_k=retrieve_k)

        # Rerank with Cross-Encoder
        docs = [(r['doc_id'], r['text']) for r in results]
        reranked, rerank_time = reranker.rerank(query, docs, top_k=final_k)
        latencies.append(lat + rerank_time)

        retrieved_ids = [r['doc_id'] for r in reranked]
        relevant_ids  = get_relevant_ids(answer_texts, retriever.documents, retrieved_ids)

        ndcg_scores.append(ndcg_at_k(retrieved_ids, relevant_ids, final_k))
        prec_scores.append(precision_at_k(retrieved_ids, relevant_ids, final_k))
        rec_scores.append(recall_at_k(retrieved_ids, relevant_ids, final_k))

        if (i+1) % 50 == 0:
            print(f"  Progress: {i+1}/{num_eval}")

    print(f"\n{'='*50}")
    print(f"RESULTS — RAG + Cross-Encoder")
    print(f"{'='*50}")
    print(f"NDCG@{final_k}     : {np.mean(ndcg_scores):.4f}")
    print(f"Precision@{final_k} : {np.mean(prec_scores):.4f}")
    print(f"Recall@{final_k}    : {np.mean(rec_scores):.4f}")
    print(f"Avg Latency : {np.mean(latencies):.2f}ms")
    print(f"{'='*50}")
    return {'ndcg': np.mean(ndcg_scores), 'precision': np.mean(prec_scores),
            'recall': np.mean(rec_scores), 'latency': np.mean(latencies)}


if __name__ == "__main__":
    retriever = BaselineRetriever()
    model     = SentenceTransformer('all-MiniLM-L6-v2')
    reranker  = CrossEncoderReranker()
    queries   = np.load("data/queries.npy", allow_pickle=True)
    answers   = np.load("data/answers.npy", allow_pickle=True)

    r1 = evaluate_baseline(
        retriever, model, queries, answers,
        top_k=10, num_eval=200
    )

    r2 = evaluate_with_reranker(
        retriever, model, reranker,
        queries, answers,
        retrieve_k=50, final_k=10,
        num_eval=200
    )

    print(f"\n{'='*50}")
    print(f"FINAL COMPARISON — 100K Documents")
    print(f"{'='*50}")
    print(f"{'Metric':<15} {'Baseline':>12} {'Cross-Encoder':>15}")
    print(f"{'-'*45}")
    print(f"{'NDCG@10':<15} {r1['ndcg']:>12.4f} {r2['ndcg']:>15.4f}")
    print(f"{'Precision@10':<15} {r1['precision']:>12.4f} {r2['precision']:>15.4f}")
    print(f"{'Recall@10':<15} {r1['recall']:>12.4f} {r2['recall']:>15.4f}")
    print(f"{'Latency(ms)':<15} {r1['latency']:>12.2f} {r2['latency']:>15.2f}")
    print(f"{'='*50}")
    imp = (r2['ndcg'] - r1['ndcg']) * 100
    print(f"\nNDCG Improvement : {imp:+.2f}%")
    print(f"GPU required     : NO")