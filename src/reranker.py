"""

Module  : ML-based Reranking
Model   : ms-marco-MiniLM-L6-v2

"""
from sentence_transformers import CrossEncoder
import numpy as np
import time

class CrossEncoderReranker:
    def __init__(self):
        print("Loading Cross-Encoder model...")
        self.model = CrossEncoder(
            'cross-encoder/ms-marco-MiniLM-L6-v2',
            max_length=512
        )
        print(f" Cross-Encoder loaded")
        print(f" Model : ms-marco-MiniLM-L6-v2")
        print(f" Runs on: CPU (client side only)")
        print(f" Privacy: Server never sees this")

    def rerank(self, query, documents, top_k=5):
        start  = time.time()
        pairs  = [[query, str(doc[1])] for doc in documents]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(scores, documents),
                        key=lambda x: x[0], reverse=True)
        elapsed = (time.time() - start) * 1000
        results = [
            {'doc_id': doc[0], 'text': doc[1], 'score': float(score)}
            for score, doc in ranked[:top_k]
        ]
        return results, elapsed


if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from sentence_transformers import SentenceTransformer
    from retrieval import BaselineRetriever

    print("="*50)
    print("CROSS ENCODER RERANKER TEST")
    print("="*50)

    retriever = BaselineRetriever()
    embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    reranker    = CrossEncoderReranker()

    test_queries = [
        "What is the treatment for diabetes?",
        "How does machine learning work?",
        "What causes climate change?"
    ]

    for query in test_queries:
        query_emb = embed_model.encode([query])[0]
        results, faiss_lat = retriever.retrieve(query_emb, top_k=10)
        docs = [(r['doc_id'], r['text']) for r in results]
        reranked, rerank_lat = reranker.rerank(query, docs, top_k=3)

        print(f"\n Query   : {query}")
        print(f"  FAISS   : {faiss_lat:.2f}ms")
        print(f"  Rerank  : {rerank_lat:.2f}ms")
        print(f" Score   : {reranked[0]['score']:.4f}")
        print(f" Result  : {str(reranked[0]['text'])[:120]}...")