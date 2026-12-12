"""
Feature Standardization (Z-Score Normalization) — Theory & Example
----------------------------------------------------------------
1. Why Standardize?
   Raw features often live on very different scales (e.g., flour in hundreds of
   grams vs. salt in a few grams). Standardization centers each feature around 0
   with unit variance so gradient descent converges faster and more stably.

2. Formula:
       z_i = (x_i - mu) / sqrt(var + eps)
   where:
       mu  = (1 / N) * sum(x_i)
       var = (1 / N) * sum((x_i - mu)^2)
       eps = 1e-8 (small constant for numerical stability)

3. Why eps = 1e-8?
   If all values in a batch are identical or the batch has only 1 item, var = 0.
   Adding eps prevents division by zero (NaN).

4. Data Leakage Rule:
   Always compute mu and var ONLY on the training set, then reuse those same
   parameters to standardize validation and test sets.
"""

import math


def standardize_features(values, eps=1e-8):
    """Standardize a 1D list of feature values to zero mean and unit variance."""
    n = len(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / n
    std = math.sqrt(var + eps)
    return [(x - mean) / std for x in values], mean, std


if __name__ == "__main__":
    # Example: raw feature values (e.g., flour in grams vs. salt in grams)
    flour_g = [180.0, 200.0, 220.0, 240.0]
    salt_g = [1.5, 2.0, 2.5, 3.0]

    flour_std, f_mean, f_std = standardize_features(flour_g, eps=1e-8)
    salt_std, s_mean, s_std = standardize_features(salt_g, eps=1e-8)

    print(f"Flour -> mean={f_mean:.2f}, std={f_std:.4f}, standardized={[round(v, 3) for v in flour_std]}")
    print(f"Salt  -> mean={s_mean:.2f}, std={s_std:.4f}, standardized={[round(v, 3) for v in salt_std]}")

    # Edge case: single-item / zero-variance batch
    single_std, single_mean, single_std_val = standardize_features([50.0], eps=1e-8)
    print(f"Single item [50.0] -> mean={single_mean:.2f}, std={single_std_val:.6f}, standardized={single_std}")
#batch normalization is equivalent to standardization when the batch size is equal to the dataset size
#