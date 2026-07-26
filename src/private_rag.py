"""

Module  : End-to-End Privacy-Preserving RAG

"""
import numpy as np
import faiss
import time
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sentence_transformers import SentenceTransformer
from encryption import ADCPE
from dp_noise import DistanceDP
from reranker import CrossEncoderReranker
from aes_cipher import AESCipher

class PrivateRAG:
    def __init__(self, epsilon=1.0, s=3.0, beta=0.2):
        print("="*55)
        print("Initializing LightPrivRAG System...")
        print("="*55)

        # Load all components
        self.model     = SentenceTransformer('all-MiniLM-L6-v2')
        self.adcpe     = ADCPE(s=s, beta=beta)
        self.dp        = DistanceDP(epsilon=epsilon)
        self.reranker  = CrossEncoderReranker()
        self.aes       = AESCipher()
        self.documents = np.load("data/documents.npy",
                                  allow_pickle=True)
        self.enc_docs  = np.load("data/encrypted_docs.npy",
                                  allow_pickle=True)
        self.epsilon   = epsilon

        # Build FAISS on encrypted embeddings
        enc_emb = np.load(
            "embeddings/encrypted_embeddings.npy"
        ).astype('float32')
        self.index = faiss.IndexFlatL2(enc_emb.shape[1])
        self.index.add(enc_emb)

        print(f" Model loaded      : all-MiniLM-L6-v2")
        print(f" Documents loaded  : {len(self.documents)}")
        print(f" Encrypted index   : {self.index.ntotal}")
        print(f" Epsilon           : {epsilon}")
        print(f" Privacy level     : {self.dp._privacy_level()}")
        print(f" GPU required      : NO")
        print("="*55)

    def private_query(self, query_text, final_k=5):
        timings = {}

        # Step 1: Embed locally
        t = time.time()
        query_emb = self.model.encode([query_text])[0]
        timings['1_embed'] = (time.time()-t)*1000

        # Step 2: Add DP noise
        t = time.time()
        noisy_emb, exp_k = self.dp.add_noise(query_emb)
        timings['2_dp_noise'] = (time.time()-t)*1000

        # Step 3: ADCPE encrypt
        t = time.time()
        enc_query = self.adcpe.encrypt_query(noisy_emb)
        timings['3_encrypt'] = (time.time()-t)*1000

        # Step 4: Server search (blind)
        t = time.time()
        enc_q = enc_query.reshape(1,-1).astype('float32')
        distances, indices = self.index.search(enc_q, exp_k)
        timings['4_server_search'] = (time.time()-t)*1000

        # Step 5: AES decrypt docs
        t = time.time()
        retrieved = [
            (int(idx), self.aes.decrypt_document(
                self.enc_docs[idx]))
            for idx in indices[0]
        ]
        timings['5_aes_decrypt'] = (time.time()-t)*1000

        # Step 6: Cross-Encoder rerank
        t = time.time()
        reranked, _ = self.reranker.rerank(
            query_text, retrieved, top_k=final_k
        )
        timings['6_rerank'] = (time.time()-t)*1000

        timings['total'] = sum(timings.values())
        return reranked, timings


if __name__ == "__main__":
    system = PrivateRAG(epsilon=5.0)

    test_queries = [
        "What is the treatment for diabetes?",
        "How does machine learning work?",
        "What causes climate change?"
    ]

    print("\nPRIVATE RAG — END-TO-END TEST")
    print("="*55)

    for query in test_queries:
        results, timings = system.private_query(query)

        print(f"\n Query: {query}")
        print(f"  Timings:")
        for step, t in timings.items():
            print(f"   {step:<20}: {t:.2f}ms")
        print(f" Top Result:")
        print(f"   {str(results[0]['text'])[:150]}...")
        print(f"   Score: {results[0]['score']:.4f}")