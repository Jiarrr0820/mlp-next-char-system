"""輸入 1 個字，輸出第 2 個字機率的 MLP（只用 numpy）。

字編號 -> Embedding(dim) -> Linear(hidden) -> ReLU -> Linear(dim) -> 輸出層 -> Softmax
"""
import numpy as np


class CharMLP:
    def __init__(self, vocab, dim=128, hidden=256, seed=0):
        rng = np.random.default_rng(seed)

        def init(rows, cols, std):
            return (rng.standard_normal((rows, cols)) * std).astype(np.float32)

        self.chars = list(vocab)
        self.index = {c: i for i, c in enumerate(self.chars)}
        v = len(self.chars)
        self.p = {
            "emb": init(v, dim, 1.0),
            "w1": init(dim, hidden, (2 / dim) ** 0.5),
            "b1": np.zeros(hidden, np.float32),
            "w2": init(hidden, dim, (1 / hidden) ** 0.5),
            "b2": np.zeros(dim, np.float32),
            "out": init(dim, v, 0.02),
            "bias": np.zeros(v, np.float32),
        }

    def forward(self, x):
        p = self.p
        e = p["emb"][x]
        z = e @ p["w1"] + p["b1"]
        h = np.maximum(z, 0)
        d = h @ p["w2"] + p["b2"]
        logits = d @ p["out"] + p["bias"]
        logits = logits - logits.max(axis=1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        return logp, (x, e, z, h, d)

    def loss_and_grads(self, x, target):
        """target[i] 是第 i 個輸入字的「下一字機率分布」；x 內的字不可重複。"""
        p = self.p
        logp, (x, e, z, h, d) = self.forward(x)
        n = len(x)
        loss = -(target * logp).sum() / n
        g = (np.exp(logp) - target) / n
        gd = g @ p["out"].T
        gh = (gd @ p["w2"].T) * (z > 0)
        grads = {
            "out": d.T @ g, "bias": g.sum(0),
            "w2": h.T @ gd, "b2": gd.sum(0),
            "w1": e.T @ gh, "b1": gh.sum(0),
        }
        ge = np.zeros_like(p["emb"])
        ge[x] = gh @ p["w1"].T
        grads["emb"] = ge
        return float(loss), grads

    def predict(self, char, top=10):
        """回傳 [(字, 機率), ...]；不認得的字會丟出 KeyError。"""
        logp, _ = self.forward(np.array([self.index[char]]))
        prob = np.exp(logp[0])
        return [(self.chars[i], float(prob[i])) for i in np.argsort(-prob)[:top]]

    def n_params(self):
        return sum(a.size for a in self.p.values())

    def save(self, path):
        # 用 16 位元浮點數存檔，檔案小一半
        np.savez(path, chars=np.array(self.chars),
                 **{k: a.astype(np.float16) for k, a in self.p.items()})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            m = cls.__new__(cls)
            m.chars = f["chars"].tolist()
            m.index = {c: i for i, c in enumerate(m.chars)}
            m.p = {k: f[k].astype(np.float32) for k in f.files if k != "chars"}
        return m
