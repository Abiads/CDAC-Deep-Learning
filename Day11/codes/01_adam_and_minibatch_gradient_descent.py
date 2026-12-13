import numpy as np


def iter_minibatches(X, Y, batch_size=32, shuffle=True, drop_last=False, seed=42):
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    n = X.shape[0]
    if Y.shape[0] != n:
        raise ValueError(f"X and Y row counts mismatch: {n} vs {Y.shape[0]}")
    if shuffle:
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n)
    else:
        indices = np.arange(n)

    for start in range(0, n, batch_size):
        batch_idx = indices[start : start + batch_size]
        if drop_last and batch_idx.shape[0] < batch_size:
            continue
        yield X[batch_idx], Y[batch_idx]


class AdamNumPy:
    def __init__(self, shapes, lr=1e-2, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = float(lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.t = 0
        self.m = {k: np.zeros(shp, dtype=np.float64) for k, shp in shapes.items()}
        self.v = {k: np.zeros(shp, dtype=np.float64) for k, shp in shapes.items()}

    def step(self, params, grads):
        self.t += 1
        b1_corr = 1.0 - (self.beta1 ** self.t)
        b2_corr = 1.0 - (self.beta2 ** self.t)
        for k in params:
            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[k] / b1_corr
            v_hat = self.v[k] / b2_corr
            params[k] = params[k] - self.lr * (m_hat / (np.sqrt(v_hat) + self.eps))
        return params


def main():
    rng = np.random.default_rng(42)
    X_toy = rng.normal(0.0, 1.0, size=(120, 2))
    w_true = np.array([[2.0], [-1.5]])
    b_true = np.array([[0.5]])
    Y_toy = X_toy @ w_true + b_true + rng.normal(0.0, 0.1, size=(120, 1))

    params = {"w": np.zeros((2, 1)), "b": np.zeros((1, 1))}
    adam = AdamNumPy({"w": (2, 1), "b": (1, 1)}, lr=0.08)

    for epoch in range(1, 26):
        for xb, yb in iter_minibatches(X_toy, Y_toy, batch_size=24, shuffle=True, seed=42 + epoch):
            pred = xb @ params["w"] + params["b"]
            err = pred - yb
            m_b = xb.shape[0]
            grads = {
                "w": (xb.T @ err) / m_b,
                "b": np.sum(err, axis=0, keepdims=True) / m_b,
            }
            params = adam.step(params, grads)

    mse = float(np.mean((X_toy @ params["w"] + params["b"] - Y_toy) ** 2))
    print(
        f"Final MSE: {mse:.5f} | w: {params['w'].ravel().round(3)} | "
        f"b: {params['b'].ravel().round(3)} | steps: {adam.t}"
    )


if __name__ == "__main__":
    main()
