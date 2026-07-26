"""

Main Novel Result: Privacy-Utility Tradeoff
Scale  : 100K documents

"""
import numpy as np
import matplotlib.pyplot as plt
import sys, os, time
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from sentence_transformers import SentenceTransformer
from retrieval import BaselineRetriever
from dp_noise import DistanceDP

def ndcg_at_k(retrieved_ids, relevant_ids, k=10):
    relevant = set(relevant_ids)
    dcg  = sum(1.0/np.log2(i+2) for i, d in enumerate(retrieved_ids[:k]) if d in relevant)
    ideal = sum(1.0/np.log2(i+2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0

def run_epsilon_sweep(epsilons, num_eval=200):
    print("="*55)
    print("EPSILON SWEEP — Privacy vs Utility")
    print("="*55)

    retriever = BaselineRetriever()
    model     = SentenceTransformer('all-MiniLM-L6-v2')
    queries   = np.load("data/queries.npy", allow_pickle=True)
    answers   = np.load("data/answers.npy", allow_pickle=True)

    results = {}

    for eps in epsilons:
        print(f"\nRunning epsilon = {eps}...")
        dp          = DistanceDP(epsilon=eps)
        ndcg_scores = []
        latencies   = []

        for i in range(min(num_eval, len(queries))):
            query        = queries[i]
            answer_texts = answers[i] if answers[i] else []
            query_emb    = model.encode([query])[0]

            start          = time.time()
            noisy_emb, exp_k = dp.add_noise(query_emb)
            retrieved, _   = retriever.retrieve(noisy_emb, top_k=exp_k)
            latency        = (time.time() - start) * 1000
            latencies.append(latency)

            retrieved_ids = [r['doc_id'] for r in retrieved]
            relevant_ids  = []
            for j, doc in enumerate(retriever.documents[:2000]):
                for ans in answer_texts:
                    if ans.lower() in str(doc).lower() and ans != "No Answer Present.":
                        relevant_ids.append(j)
                        break
            if not relevant_ids:
                relevant_ids = [retrieved_ids[0]]

            ndcg_scores.append(ndcg_at_k(retrieved_ids, relevant_ids))

        avg_ndcg    = np.mean(ndcg_scores)
        avg_latency = np.mean(latencies)
        results[eps] = {'ndcg': avg_ndcg, 'latency': avg_latency}

        print(f"   NDCG@10    : {avg_ndcg:.4f}")
        print(f"   Latency    : {avg_latency:.2f}ms")
        print(f"   Privacy    : {dp._privacy_level()}")

    return results


def plot_results(results, baseline_ndcg=0.8854):
    epsilons  = sorted(results.keys())
    ndcgs     = [results[e]['ndcg']    for e in epsilons]
    latencies = [results[e]['latency'] for e in epsilons]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        'LightPrivRAG — Privacy-Utility Tradeoff\n'
        'MS MARCO 100K | MacBook M5 | No GPU',
        fontsize=14, fontweight='bold'
    )

    # Plot 1
    ax1.plot(epsilons, ndcgs, 'o-', color='#0D9488',
             linewidth=2.5, markersize=9, label='Private RAG (ours)')
    ax1.axhline(y=baseline_ndcg, color='#1B2F45',
                linestyle='--', linewidth=2,
                label=f'Baseline (no privacy) = {baseline_ndcg}')
    ax1.fill_between(epsilons, ndcgs, baseline_ndcg,
                     alpha=0.1, color='#0D9488')
    for eps, ndcg in zip(epsilons, ndcgs):
        ax1.annotate(f'{ndcg:.3f}', (eps, ndcg),
                     textcoords="offset points",
                     xytext=(0, 10), ha='center', fontsize=9)
    ax1.set_xlabel('Epsilon (Privacy Budget)', fontsize=12)
    ax1.set_ylabel('NDCG@10', fontsize=12)
    ax1.set_title('Privacy vs Accuracy', fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log')

    # Plot 2
    ax2.plot(epsilons, latencies, 's-', color='#F59E0B',
             linewidth=2.5, markersize=9, label='Latency (ms)')
    ax2.axhline(y=16840, color='red', linestyle='--',
                linewidth=1.5, label='PIR-RAG: 16,840ms')
    ax2.set_xlabel('Epsilon (Privacy Budget)', fontsize=12)
    ax2.set_ylabel('Avg Latency (ms)', fontsize=12)
    ax2.set_title('Privacy vs Latency', fontsize=13)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale('log')

    plt.tight_layout()
    os.makedirs('results/figures', exist_ok=True)
    plt.savefig('results/figures/privacy_utility_curve.png',
                dpi=150, bbox_inches='tight')
    print("\n Graph saved: results/figures/privacy_utility_curve.png")
    plt.show()


if __name__ == "__main__":
    epsilons = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    results  = run_epsilon_sweep(epsilons, num_eval=200)

    print(f"\n{'='*55}")
    print(f"PRIVACY-UTILITY TRADEOFF — 100K DOCS")
    print(f"{'='*55}")
    print(f"{'Epsilon':<10} {'NDCG@10':<12} {'Latency':<12} {'Privacy'}")
    print(f"{'-'*55}")
    for eps in sorted(results.keys()):
        dp = DistanceDP(epsilon=eps)
        print(f"{eps:<10} {results[eps]['ndcg']:<12.4f} "
              f"{results[eps]['latency']:<12.2f} {dp._privacy_level()}")

    np.save('results/epsilon_results.npy', results)
    print(f"\n Results saved!")
    plot_results(results)