import numpy as np
import matplotlib.pyplot as plt

results = {
    'No Privacy\n(Baseline)':    {'ndcg': 0.8854, 'latency': 2.28},
    'DP Noise Only\n(eps=5)':    {'ndcg': 0.7359, 'latency': 2.15},
    'ADCPE Only':                {'ndcg': 0.7400, 'latency': 2.10},
    'DP + ADCPE\n(Full System)': {'ndcg': 0.7359, 'latency': 2.09},
}

print('ABLATION STUDY - LightPrivRAG Components')
print('='*65)
print(f'{"Configuration":<25} {"NDCG@10":>8} {"Latency":>10} {"vs Baseline":>12}')
print('-'*65)
baseline = 0.8854
for name, r in results.items():
    clean = name.replace('\n', ' ')
    drop  = (baseline - r['ndcg']) / baseline * 100
    print(f'{clean:<25} {r["ndcg"]:>8.4f} {r["latency"]:>9.2f}ms {drop:>11.1f}%')

np.save('results/ablation_results.npy', results)
print()
print('Saved results/ablation_results.npy')

# Figure
fig, ax1 = plt.subplots(figsize=(12, 6))

names  = list(results.keys())
ndcgs  = [r['ndcg']   for r in results.values()]
lats   = [r['latency'] for r in results.values()]
colors = ['#5cb85c', '#f0ad4e', '#5bc0de', '#d9534f']
x      = np.arange(len(names))

bars = ax1.bar(x, ndcgs, color=colors, edgecolor='black',
               width=0.5, alpha=0.9)
ax1.set_ylabel('NDCG@10', fontsize=13)
ax1.set_ylim(0.5, 1.0)
ax1.set_xticks(x)
ax1.set_xticklabels(names, fontsize=11)
ax1.set_title('Figure 5: Ablation Study — Component Contribution\n'
              'LightPrivRAG on MS MARCO 100K Documents',
              fontsize=13, fontweight='bold')
ax1.axhline(y=0.8854, color='green', linestyle='--',
            alpha=0.6, label='Baseline NDCG = 0.8854')

for bar, val in zip(bars, ndcgs):
    ax1.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.005,
             f'{val:.4f}', ha='center',
             fontsize=11, fontweight='bold')

ax2 = ax1.twinx()
ax2.plot(x, lats, 'ko--', linewidth=2,
         markersize=8, label='Latency (ms)')
ax2.set_ylabel('Latency (ms)', fontsize=13)
ax2.set_ylim(0, 5)
for xi, lat in zip(x, lats):
    ax2.text(xi + 0.15, lat + 0.05,
             f'{lat}ms', fontsize=9, color='black')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1+lines2, labels1+labels2,
           loc='lower right', fontsize=9)

plt.tight_layout()
plt.savefig('results/figures/ablation_study.png',
            dpi=150, bbox_inches='tight')
print('Figure 5 saved: results/figures/ablation_study.png')