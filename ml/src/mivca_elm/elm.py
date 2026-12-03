import numpy as np


class ELM:
    """Single-hidden-layer ELM, tanh activation, random fixed (a, b)."""

    def __init__(self, n_in: int, n_hidden: int = 250, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.a = rng.uniform(-1, 1, size=(n_in, n_hidden))
        self.b = rng.uniform(-1, 1, size=n_hidden)
        self.beta = np.zeros(n_hidden)

    def hidden(self, X: np.ndarray) -> np.ndarray:
        return np.tanh(X @ self.a + self.b)

    def output(self, X: np.ndarray) -> np.ndarray:
        return self.hidden(X) @ self.beta

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.output(X) > threshold).astype(int)
