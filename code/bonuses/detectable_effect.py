"""Smallest effect the bonus trial could detect with 80% power, from its published 95% intervals."""
from scipy.stats import norm

INTERVALS = {"weeks paid": (-.69, .17), "early exit, points": (-.86, 2.90), "benefits paid, dollars": (-92.27, 57.68)}
for outcome, (low, high) in INTERVALS.items():
    error = (high - low) / (2 * norm.ppf(.975))
    print(f"{outcome}: standard error {error:.2f}, detectable effect {(norm.ppf(.975) + norm.ppf(.80)) * error:.2f}")
