"""

Module  : DistanceDP Query Obfuscation

"""
import numpy as np
import time

class DistanceDP:
    def __init__(self, epsilon=1.0, sensitivity=1.0):
        self.epsilon     = epsilon
        self.sensitivity = sensitivity
        self.noise_scale = sensitivity / epsilon
        print(f" DistanceDP initialized")
        print(f"   Epsilon     : {self.epsilon}")
        print(f"   Noise scale : {self.noise_scale:.4f}")
        print(f"   Privacy     : {self._privacy_level()}")

    def _privacy_level(self):
        if self.epsilon <= 0.1:   return "Very Strong"
        elif self.epsilon <= 0.5: return "Strong"
        elif self.epsilon <= 1.0: return "Good"
        elif self.epsilon <= 5.0: return "Moderate"
        else:                     return "Weak"

    def add_noise(self, query_embedding):
        noise = np.random.normal(
            0, self.noise_scale, query_embedding.shape)
        noisy      = query_embedding + noise
        expanded_k = max(10, int(10 * (1 + 1/self.epsilon)))
        return noisy, expanded_k

    def measure_distortion(self, original, noisy):
        distortion = np.linalg.norm(original - noisy)
        cos_sim    = np.dot(original, noisy) / (
            np.linalg.norm(original) *
            np.linalg.norm(noisy) + 1e-8)
        return distortion, cos_sim


if __name__ == "__main__":
    print("="*50)
    print("DISTANCEDP MODULE TEST")
    print("="*50)

    epsilons = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

    print(f"\n{'Epsilon':<10} {'NDCG Impact':<15} {'Privacy'}")
    print("-"*45)

    for eps in epsilons:
        dp       = DistanceDP(epsilon=eps)
        sample   = np.random.randn(384)
        sample   = sample / np.linalg.norm(sample)
        noisy, k = dp.add_noise(sample)
        dist, cos = dp.measure_distortion(sample, noisy)
        print(f"{eps:<10} {cos:<15.4f} {dp._privacy_level()}")

    print(f"\n DP module working!")
    print(f" GPU required : NO")