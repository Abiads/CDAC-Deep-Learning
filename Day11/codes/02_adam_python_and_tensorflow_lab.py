import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split


def sigmoid(z):
    zc = np.clip(z, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-zc))


def bce_loss(y_true, y_prob, eps=1e-7):
    p = np.clip(y_prob, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


class NumPyMLPAdam:
    def __init__(self, dims, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, seed=42):
        rng = np.random.default_rng(seed)
        self.dims = dims
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

        self.params = {}
        self.m = {}
        self.v = {}
        for i in range(len(dims) - 1):
            scale = np.sqrt(2.0 / (dims[i] + dims[i + 1]))
            wk = f"W{i + 1}"
            bk = f"b{i + 1}"
            self.params[wk] = rng.normal(0.0, scale, size=(dims[i], dims[i + 1])).astype(np.float64)
            self.params[bk] = np.zeros((1, dims[i + 1]), dtype=np.float64)
            self.m[wk] = np.zeros_like(self.params[wk])
            self.m[bk] = np.zeros_like(self.params[bk])
            self.v[wk] = np.zeros_like(self.params[wk])
            self.v[bk] = np.zeros_like(self.params[bk])

    def forward(self, X):
        a = X.astype(np.float64)
        caches = []
        for i in range(len(self.dims) - 2):
            z = a @ self.params[f"W{i + 1}"] + self.params[f"b{i + 1}"]
            h = np.tanh(z)
            caches.append((a, h))
            a = h
        z_out = a @ self.params[f"W{len(self.dims) - 1}"] + self.params[f"b{len(self.dims) - 1}"]
        prob = sigmoid(z_out)
        return prob, caches, a

    def step_minibatch(self, X_b, Y_b, use_adam=True):
        m_batch = X_b.shape[0]
        prob, caches, a_last = self.forward(X_b)
        grads = {}
        L = len(self.dims) - 1
        dz = (prob - Y_b.astype(np.float64)) / m_batch
        grads[f"W{L}"] = a_last.T @ dz
        grads[f"b{L}"] = np.sum(dz, axis=0, keepdims=True)
        da = dz @ self.params[f"W{L}"].T

        for i in reversed(range(L - 1)):
            a_prev, h = caches[i]
            dz = da * (1.0 - h ** 2)
            grads[f"W{i + 1}"] = a_prev.T @ dz
            grads[f"b{i + 1}"] = np.sum(dz, axis=0, keepdims=True)
            if i > 0:
                da = dz @ self.params[f"W{i + 1}"].T

        if use_adam:
            self.t += 1
            b1_c = 1.0 - (self.beta1 ** self.t)
            b2_c = 1.0 - (self.beta2 ** self.t)
            for k, g in grads.items():
                self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
                self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
                m_hat = self.m[k] / b1_c
                v_hat = self.v[k] / b2_c
                self.params[k] -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps))
        else:
            for k, g in grads.items():
                self.params[k] -= self.lr * g


def train_numpy_model(X_tr, Y_tr, X_va, Y_va, use_adam=True, lr=0.01, epochs=40, batch_size=32, seed=42):
    model = NumPyMLPAdam([X_tr.shape[1], 24, 24, 1], lr=lr, seed=seed)
    rng = np.random.default_rng(seed)
    n = X_tr.shape[0]
    val_losses = []
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            model.step_minibatch(X_tr[idx], Y_tr[idx], use_adam=use_adam)
        va_prob, _, _ = model.forward(X_va)
        val_losses.append(bce_loss(Y_va, va_prob))
    return model, val_losses


def main():
    # 1. Dataset & leak-free split / scaling
    X_raw, y_1d = make_moons(n_samples=600, noise=0.22, random_state=42)
    X_tv, X_te, y_tv, y_te = train_test_split(
        X_raw, y_1d, test_size=0.20, random_state=42, stratify=y_1d
    )
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tv, y_tv, test_size=0.25, random_state=42, stratify=y_tv
    )

    mean = np.mean(X_tr, axis=0, keepdims=True)
    std = np.std(X_tr, axis=0, keepdims=True) + 1e-8

    X_train = ((X_tr - mean) / std).astype(np.float32)
    X_val = ((X_va - mean) / std).astype(np.float32)
    X_test = ((X_te - mean) / std).astype(np.float32)

    Y_train = y_tr.reshape(-1, 1).astype(np.float32)
    Y_val = y_va.reshape(-1, 1).astype(np.float32)
    Y_test = y_te.reshape(-1, 1).astype(np.float32)

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # 2. Pure NumPy Mini-Batch SGD vs Adam
    m_sgd, v_sgd = train_numpy_model(
        X_train, Y_train, X_val, Y_val, use_adam=False, lr=0.05, epochs=40, batch_size=32, seed=42
    )
    m_adam_np, v_adam_np = train_numpy_model(
        X_train, Y_train, X_val, Y_val, use_adam=True, lr=0.01, epochs=40, batch_size=32, seed=42
    )

    p_sgd_te, _, _ = m_sgd.forward(X_test)
    p_adam_te, _, _ = m_adam_np.forward(X_test)
    print(f"NumPy Mini-Batch SGD  Test BCE: {bce_loss(Y_test, p_sgd_te):.4f} | Acc: {np.mean((p_sgd_te >= 0.5) == Y_test):.2%}")
    print(f"NumPy Mini-Batch Adam Test BCE: {bce_loss(Y_test, p_adam_te):.4f} | Acc: {np.mean((p_adam_te >= 0.5) == Y_test):.2%}")

    # 3. TensorFlow / Keras Adam
    tf_val_losses = None
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(42)
        tf_model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(X_train.shape[1],)),
            tf.keras.layers.Dense(24, activation="tanh"),
            tf.keras.layers.Dense(24, activation="tanh"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        tf_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.01, beta_1=0.9, beta_2=0.999, epsilon=1e-8),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        history = tf_model.fit(
            X_train,
            Y_train,
            validation_data=(X_val, Y_val),
            batch_size=32,
            epochs=40,
            verbose=0,
        )
        tf_val_losses = [float(x) for x in history.history["val_loss"]]
        tf_test_bce, tf_test_acc = [float(x) for x in tf_model.evaluate(X_test, Y_test, verbose=0)]
        print(f"TensorFlow Adam Test BCE: {tf_test_bce:.4f} | Acc: {tf_test_acc:.2%}")
    except ImportError:
        print("TensorFlow is not installed in this environment; install tensorflow to run the Keras section.")

    # 4. Comparison curve
    plt.figure(figsize=(8.5, 4.5))
    plt.plot(v_sgd, label="NumPy Mini-Batch SGD", linewidth=1.8)
    plt.plot(v_adam_np, label="NumPy Mini-Batch Adam", linewidth=1.8)
    if tf_val_losses is not None:
        plt.plot(tf_val_losses, label="TensorFlow Keras Adam", linestyle="--", linewidth=1.8)
    plt.title("Validation BCE Loss Across Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Validation BCE Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # 5. Misclassified diagnostics
    probs_te, _, _ = m_adam_np.forward(X_test)
    preds_te = (probs_te >= 0.5).astype(np.float32)
    mis_idx = np.where(preds_te[:, 0] != Y_test[:, 0])[0]
    print(f"Total test samples: {Y_test.shape[0]} | Misclassified: {mis_idx.size}")
    for i in mis_idx[:5]:
        print(f"  idx={i:3d} | x={np.round(X_test[i], 2)} | y={int(Y_test[i, 0])} | p={probs_te[i, 0]:.3f}")


if __name__ == "__main__":
    main()
