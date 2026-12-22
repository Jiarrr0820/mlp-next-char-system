"""訓練並與統計表比較。資料每行格式：詞語<TAB>頻率

用法：python train.py --data data/essay.txt
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from model import CharMLP


def is_han(c):
    return "\u4e00" <= c <= "\u9fff" or "\u3400" <= c <= "\u4dbf"


def load_pairs(path):
    """把詞語拆成相鄰兩字並累加頻率，例如 圖書館 -> 圖書、書館。"""
    pairs = Counter()
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 2:
                continue
            try:
                freq = int(float(cols[1]))
            except ValueError:
                continue
            if freq > 0:
                word = cols[0].replace("臺", "台")  # 合併異體字
                for a, b in zip(word, word[1:]):
                    if is_han(a) and is_han(b):
                        pairs[a, b] += freq
    return pairs


def build_counts(pairs, max_vocab):
    freq = Counter()
    for (a, b), n in pairs.items():
        freq[a] += n
        freq[b] += n
    vocab = [c for c, _ in freq.most_common(max_vocab)]
    index = {c: i for i, c in enumerate(vocab)}
    counts = np.zeros((len(vocab), len(vocab)), np.int64)
    for (a, b), n in pairs.items():
        if a in index and b in index:
            counts[index[a], index[b]] = n
    return vocab, counts


def normalize(counts):
    return (counts / np.maximum(counts.sum(1, keepdims=True), 1)).astype(np.float32)


def bigram_table(train):
    """對照組：統計表，混入少量整體字頻，避免沒看過的組合機率為 0。"""
    unigram = (train.sum(0) + 1) / (train.sum() + train.shape[0])
    n = train.sum(1, keepdims=True)
    return (train + 5 * unigram) / (n + 5)


def model_table(model):
    v = len(model.chars)
    return np.concatenate([np.exp(model.forward(np.arange(i, min(i + 512, v)))[0])
                           for i in range(0, v, 512)])


def evaluate(table, counts):
    total = counts.sum()
    top5 = np.argpartition(-table, 4, axis=1)[:, :5]
    best = table.argmax(1)
    loss = -(counts * np.log(np.maximum(table, 1e-12))).sum() / total
    return {
        "loss": loss,
        "ppl": float(np.exp(loss)),
        "top1": counts[np.arange(len(best)), best].sum() / total,
        "top5": np.take_along_axis(counts, top5, 1).sum() / total,
    }


def show(name, r):
    print(f"{name:<8} loss {r['loss']:.3f} | perplexity {r['ppl']:.1f} | "
          f"Top-1 {r['top1']:.1%} | Top-5 {r['top5']:.1%}", flush=True)


def train(model, counts, val, seconds, lr, batch, seed, power=0.7):
    """依時間訓練，學習率逐步降低；保留驗證損失最低的版本，回傳過程紀錄。"""
    history = []
    rng = np.random.default_rng(seed)
    target = normalize(counts)
    n = counts.sum(1)
    rows = np.flatnonzero(n)
    # 常見字多練；power 越小，少見字分到的練習越多
    weight = n[rows] ** power
    weight = weight / weight.sum()
    batch = min(batch, len(rows))
    m = {k: np.zeros_like(a) for k, a in model.p.items()}
    s = {k: np.zeros_like(a) for k, a in model.p.items()}
    best, best_p = np.inf, None
    start = time.time()
    next_eval, step, done = seconds / 10, 0, 0.0
    while done < 1:
        step += 1
        x = rng.choice(rows, batch, replace=False, p=weight)
        _, grads = model.loss_and_grads(x, target[x])
        rate = lr * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * done)))
        for k, g in grads.items():
            m[k] += 0.1 * (g - m[k])
            s[k] += 0.001 * (g * g - s[k])
            model.p[k] -= (rate / (1 - 0.9 ** step)) * m[k] / (
                np.sqrt(s[k] / (1 - 0.999 ** step)) + 1e-8)
        elapsed = time.time() - start
        done = min(elapsed / seconds, 1.0)
        if elapsed >= next_eval or done >= 1:
            next_eval += seconds / 10
            r = evaluate(model_table(model), val)
            show(f"{step} 步", r)
            history.append({"step": step, "loss": float(r["loss"])})
            if r["loss"] < best:
                best = r["loss"]
                best_p = {k: a.copy() for k, a in model.p.items()}
    model.p = best_p
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/essay.txt")
    ap.add_argument("--out", default="model.npz")
    ap.add_argument("--vocab", type=int, default=5000)
    ap.add_argument("--seconds", type=float, default=240, help="訓練秒數")
    ap.add_argument("--lr", type=float, default=8e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--power", type=float, default=0.7, help="抽樣時字頻的次方")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")

    vocab, counts = build_counts(load_pairs(a.data), a.vocab)
    # 依出現次數隨機切成 80% 訓練、10% 驗證、10% 測試
    rng = np.random.default_rng(a.seed)
    held = rng.binomial(counts, 0.2)
    val = rng.binomial(held, 0.5)
    test, tr = held - val, counts - held

    model = CharMLP(vocab, a.dim, a.hidden, a.seed)
    print(f"字表 {len(vocab)} 字 | 不同的兩字組合 {np.count_nonzero(counts)} 種 | "
          f"參數 {model.n_params():,}")
    history = train(model, tr, val, a.seconds, a.lr, a.batch, a.seed, a.power)
    print("--- 測試集 ---")
    result = {"table": evaluate(bigram_table(tr), test),
              "mlp": evaluate(model_table(model), test)}
    show("統計表", result["table"])
    show("MLP", result["mlp"])
    model.save(a.out)
    log = {"settings": vars(a), "history": history, "test": result}
    Path(a.out).with_suffix(".json").write_text(
        json.dumps(log, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("已存檔：", a.out)


if __name__ == "__main__":
    main()
