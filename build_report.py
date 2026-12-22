"""把模型、資料摘要與程式碼打包成單一離線網頁 report.html。

用法：python build_report.py
"""
import ast
import base64
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from model import CharMLP
from train import build_counts, load_pairs

HERE = Path(__file__).parent


def snippet(file, name):
    """直接從原始檔取出函式，網頁上的 code 才不會和實際程式不同步。"""
    src = (HERE / file).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            lines = src.splitlines()[node.lineno - 1:node.end_lineno]
            pad = node.col_offset
            return "\n".join(s[pad:] for s in lines)
    raise ValueError(f"{file} 找不到 {name}")


def main():
    model = CharMLP.load(HERE / "model.npz")
    log = json.loads((HERE / "model.json").read_text(encoding="utf-8"))
    data = HERE / "data" / "essay.txt"

    pairs = load_pairs(data)
    vocab, counts = build_counts(pairs, len(model.chars))
    assert vocab == model.chars, "模型與資料的字表不同，請重新訓練"

    words, raw, lines = defaultdict(list), [], 0
    for line in data.read_text(encoding="utf-8-sig").splitlines():
        cols = line.split("\t")
        if len(cols) < 2:
            continue
        lines += 1
        word = cols[0].replace("臺", "台")
        try:
            freq = int(float(cols[1]))
        except ValueError:
            continue
        if len(word) > 1 and freq > 0:
            words[word[0]].append((freq, word))
    top_words = [[[w, f] for f, w in sorted(words[c], reverse=True)[:8]] for c in vocab]
    order = np.argsort(-counts, axis=1, kind="stable")[:, :10]
    stats = [[int(row.sum()), int(np.count_nonzero(row)),
              [[int(j), int(row[j])] for j in o if row[j]]]
             for row, o in zip(counts, order)]

    payload = {
        "chars": "".join(vocab),
        "shapes": {k: list(a.shape) for k, a in model.p.items()},
        "weights": {k: base64.b64encode(a.astype("<f2").tobytes()).decode()
                    for k, a in model.p.items()},
        "params": model.n_params(),
        "words": top_words,
        "stats": stats,
        "lines": lines,
        "tokens": int(counts.sum()),
        "kinds": int(np.count_nonzero(counts)),
        "log": {k: log[k] for k in ("settings", "history", "test")},
        "code": {
            "load_pairs": snippet("train.py", "load_pairs"),
            "forward": snippet("model.py", "forward"),
            "loss": snippet("model.py", "loss_and_grads"),
            "train": snippet("train.py", "train"),
            "predict": snippet("model.py", "predict"),
        },
        "files": {f: (HERE / f).read_text(encoding="utf-8")
                  for f in ("model.py", "train.py", "predict.py")},
    }
    text = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    html = (HERE / "report_template.html").read_text(encoding="utf-8")
    out = HERE / "report.html"
    out.write_text(html.replace("/*DATA*/null", text), encoding="utf-8")
    print(f"完成：{out}（{out.stat().st_size / 1e6:.1f} MB）")


if __name__ == "__main__":
    main()
