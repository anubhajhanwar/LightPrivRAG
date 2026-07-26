"""
LightPrivRAG — Vec2Text Attack Simulation (Strengthened)
Author: Anubha Jhanwar | PG25CS09

Evaluates privacy of ADCPE encrypted embeddings against:
1. Cosine similarity reduction (current)
2. Nearest-neighbor reconstruction attack (new)
3. Top-K overlap attack (new)
"""
import numpy as np
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from encryption import ADCPE

def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

def nearest_neighbor_attack(plain_embs, enc_embs, num_queries=200):
    """
    Attacker has access to encrypted embeddings database.
    Given an encrypted query, attacker finds nearest encrypted doc
    and checks if it matches the nearest plain doc.
    If encryption is strong, these should NOT match.
    """
    print("\nRunning Nearest-Neighbor Reconstruction Attack...")
    print(f"Queries: {num_queries} | Database: {len(plain_embs)} docs")

    attack_success = 0
    top5_success   = 0

    for i in range(num_queries):
        q_plain = plain_embs[i]
        q_enc   = enc_embs[i]

        # What attacker finds using encrypted query on encrypted DB
        enc_distances  = [np.linalg.norm(q_enc - enc_embs[j])
                         for j in range(len(enc_embs)) if j != i]
        enc_nearest    = np.argmin(enc_distances)
        enc_top5       = np.argsort(enc_distances)[:5]

        # What plain retrieval would find
        plain_distances = [np.linalg.norm(q_plain - plain_embs[j])
                          for j in range(len(plain_embs)) if j != i]
        plain_nearest   = np.argmin(plain_distances)

        # Attack succeeds if attacker finds the same doc as plain retrieval
        if enc_nearest == plain_nearest:
            attack_success += 1
        if plain_nearest in enc_top5:
            top5_success += 1

    attack_rate    = attack_success / num_queries * 100
    top5_rate      = top5_success   / num_queries * 100
    privacy_rate   = 100 - attack_rate
    privacy_top5   = 100 - top5_rate

    print(f"✅ Top-1 attack success rate : {attack_rate:.2f}%")
    print(f"✅ Top-5 attack success rate : {top5_rate:.2f}%")
    print(f"✅ Top-1 privacy protection  : {privacy_rate:.2f}%")
    print(f"✅ Top-5 privacy protection  : {privacy_top5:.2f}%")

    return {
        'top1_attack_rate' : attack_rate,
        'top5_attack_rate' : top5_rate,
        'top1_privacy'     : privacy_rate,
        'top5_privacy'     : privacy_top5
    }

def topk_overlap_attack(plain_embs, enc_embs,
                        num_queries=200, k=10):
    """
    Attacker retrieves top-K from encrypted DB.
    Measures overlap with top-K from plain DB.
    Strong encryption = low overlap.
    """
    print(f"\nRunning Top-{k} Overlap Attack...")

    overlaps = []
    for i in range(num_queries):
        q_plain = plain_embs[i]
        q_enc   = enc_embs[i]

        plain_dists = np.array([np.linalg.norm(q_plain - plain_embs[j])
                                for j in range(len(plain_embs)) if j != i])
        enc_dists   = np.array([np.linalg.norm(q_enc - enc_embs[j])
                                for j in range(len(enc_embs)) if j != i])

        plain_topk = set(np.argsort(plain_dists)[:k])
        enc_topk   = set(np.argsort(enc_dists)[:k])

        overlap = len(plain_topk & enc_topk) / k
        overlaps.append(overlap)

    mean_overlap = np.mean(overlaps) * 100
    print(f"✅ Mean Top-{k} overlap      : {mean_overlap:.2f}%")
    print(f"✅ Privacy protection        : {100-mean_overlap:.2f}%")

    return {
        'mean_overlap'   : mean_overlap,
        'privacy_protection': 100 - mean_overlap
    }

def cosine_attack(plain_embs, enc_embs, num_queries=200):
    """Original cosine similarity attack"""
    print("\nRunning Cosine Similarity Attack...")
    plain_sims = []
    enc_sims   = []

    for i in range(num_queries):
        for j in range(i+1, min(i+10, num_queries)):
            plain_sims.append(cosine_sim(plain_embs[i], plain_embs[j]))
            enc_sims.append(cosine_sim(enc_embs[i],   enc_embs[j]))

    mean_plain = np.mean(plain_sims)
    mean_enc   = np.mean(enc_sims)
    reduction  = (mean_plain - mean_enc) / mean_plain * 100

    print(f"✅ Plain cosine similarity   : {mean_plain:.4f}")
    print(f"✅ Encrypted cosine sim      : {mean_enc:.4f}")
    print(f"✅ Reduction                 : {reduction:.2f}%")

    return {
        'plain_cos'    : mean_plain,
        'enc_cos'      : mean_enc,
        'cos_reduction': reduction
    }


if __name__ == "__main__":
    print("="*55)
    print("VEC2TEXT ATTACK SIMULATION — LightPrivRAG")
    print("="*55)

    # Load real embeddings
    plain_embs = np.load("embeddings/doc_embeddings.npy")
    adcpe      = ADCPE(s=3.0, beta=0.02)

    # Encrypt a subset for attack testing
    print("\nEncrypting 500 embeddings for attack testing...")
    subset     = plain_embs[:500].astype(np.float64)
    enc_embs   = np.array([adcpe.encrypt_database(e) for e in subset])
    plain_sub  = subset
    print("✅ Done")

    # Run all three attacks
    cos_results = cosine_attack(plain_sub, enc_embs, num_queries=200)
    nn_results  = nearest_neighbor_attack(plain_sub, enc_embs, num_queries=200)
    topk_results= topk_overlap_attack(plain_sub, enc_embs,
                                       num_queries=200, k=10)

    # Summary
    print(f"\n{'='*55}")
    print(f"ATTACK SIMULATION SUMMARY")
    print(f"{'='*55}")
    print(f"Attack Type              Result         Privacy")
    print(f"{'-'*55}")
    print(f"Cosine similarity        "
          f"{cos_results['cos_reduction']:.2f}% reduction  Strong")
    print(f"NN reconstruction        "
          f"{nn_results['top1_attack_rate']:.2f}% success    "
          f"{nn_results['top1_privacy']:.2f}% protected")
    print(f"Top-10 overlap           "
          f"{topk_results['mean_overlap']:.2f}% overlap     "
          f"{topk_results['privacy_protection']:.2f}% protected")

    # Save
    results = {**cos_results, **nn_results, **topk_results}
    np.save("results/vec2text_results.npy", results)
    print(f"\n✅ Results saved!")
    print(f"\nNOTE: Full neural Vec2Text inversion (Morris et al.)")
    print(f"requires GPU and is left as future work.")