"""
=
Module  : FAISS-based Document Retrieval

"""
import faiss
import numpy as np
import time

class BaselineRetriever:
    def __init__(self,
                 embeddings_path="embeddings/doc_embeddings.npy",
                 documents_path="data/documents.npy"):
        print("Initializing Baseline Retriever...")
        self.documents  = np.load(documents_path,
                                   allow_pickle=True)
        self.embeddings = np.load(embeddings_path).astype('float32')
        self.dim        = self.embeddings.shape[1]
        self.index      = faiss.IndexFlatL2(self.dim)
        self.index.add(self.embeddings)
        print(f" Documents loaded  : {len(self.documents)}")
        print(f" Embedding shape   : {self.embeddings.shape}")
        print(f" FAISS index ready : {self.index.ntotal} vectors")

    def retrieve(self, query_embedding, top_k=10):
        query = query_embedding.reshape(1,-1).astype('float32')
        start = time.time()
        distances, indices = self.index.search(query, top_k)
        latency = (time.time() - start) * 1000
        results = []
        for i, idx in enumerate(indices[0]):
            results.append({
                'rank'    : i+1,
                'doc_id'  : int(idx),
                'text'    : self.documents[idx],
                'distance': float(distances[0][i])
            })
        return results, latency


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    retriever = BaselineRetriever()
    model     = SentenceTransformer('all-MiniLM-L6-v2')

    test_queries = [
        "What is the treatment for diabetes?",
        "How does machine learning work?",
        "What causes climate change?"
    ]

    print("\nBASELINE RAG — RETRIEVAL TEST")
    print("="*50)

    for query in test_queries:
        query_emb        = model.encode([query])[0]
        results, latency = retriever.retrieve(query_emb, top_k=3)
        print(f"\n Query   : {query}")
        print(f"  Latency : {latency:.2f}ms")
        print(f" Top Result:")
        print(f"   {str(results[0]['text'])[:150]}...")