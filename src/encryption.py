"""

LightPrivRAG — ADCPE Encryption Module

"""
import numpy as np
import time

class ADCPE:
    def __init__(self, s=3.0, beta=0.2, seed=42):
        self.s    = s
        self.beta = beta
        np.random.seed(seed)
        print(f" ADCPE initialized")
        print(f"   Scale factor s    : {self.s}")
        print(f"   Beta parameter    : {self.beta}")
        print(f"   DB noise bound    : {(3/8)*s*beta:.4f}")
        print(f"   Query noise bound : {(1/8)*s*beta:.4f}")

    def encrypt_database(self, embedding):
        noise = np.random.normal(0, (3/8)*self.s*self.beta, embedding.shape)
        return self.s * embedding + noise

    def encrypt_query(self, embedding):
        noise = np.random.normal(0, (1/8)*self.s*self.beta, embedding.shape)
        return self.s * embedding + noise

    def decrypt(self, encrypted):
        return encrypted / self.s

    def encrypt_all_documents(self, embeddings, save_path="embeddings"):
        print(f"\nEncrypting {len(embeddings)} embeddings...")
        start     = time.time()
        encrypted = np.array([self.encrypt_database(emb) for emb in embeddings])
        elapsed   = time.time() - start
        print(f" Encryption complete!")
        print(f"   Time taken   : {elapsed:.2f}s")
        print(f"   Time per doc : {elapsed/len(embeddings)*1000:.3f}ms")
        np.save(f"{save_path}/encrypted_embeddings.npy", encrypted)
        print(f" Saved to {save_path}/encrypted_embeddings.npy")
        return encrypted


def verify_distance_preservation(adcpe, num_tests=1000, dim=384):
    print(f"\nVerifying distance preservation ({num_tests} tests)...")
    preserved = 0
    for _ in range(num_tests):
        q  = np.random.randn(dim)
        d1 = np.random.randn(dim)
        d2 = np.random.randn(dim)

        plain_closer = np.linalg.norm(q - d1) < np.linalg.norm(q - d2)

        eq = adcpe.encrypt_query(q)
        ed1 = adcpe.encrypt_database(d1)
        ed2 = adcpe.encrypt_database(d2)

        enc_closer = np.linalg.norm(eq - ed1) < np.linalg.norm(eq - ed2)

        if plain_closer == enc_closer:
            preserved += 1

    rate = preserved / num_tests * 100
    print(f" Distance preservation : {rate:.2f}%")
    print(f"   Tests passed         : {preserved}/{num_tests}")
    return rate


if __name__ == "__main__":
    print("="*50)
    print("ADCPE ENCRYPTION TEST")
    print("="*50)

    adcpe      = ADCPE(s=3.0, beta=0.2)
    embeddings = np.load("embeddings/doc_embeddings.npy")
    print(f"\n Embeddings loaded: {embeddings.shape}")

    encrypted = adcpe.encrypt_all_documents(embeddings)
    rate      = verify_distance_preservation(adcpe)

    print(f"\n{'='*50}")
    print(f"ADCPE SUMMARY")
    print(f"{'='*50}")
    print(f"Documents encrypted  : {len(embeddings)}")
    print(f"Distance preservation: {rate:.2f}%")
    print(f"GPU required         : NO")
    print(f"{'='*50}")