"""輸入第一個字，列出第二個字的機率。

用法：python predict.py        （互動模式，直接按 Enter 離開）
      python predict.py 今
"""
import argparse
import sys
from pathlib import Path

from model import CharMLP


def show(model, char, top):
    char = char.replace("臺", "台")  # 和訓練資料一致
    if len(char) != 1:
        print("請只輸入一個字。")
        return
    if char not in model.index:
        print(f"字表裡沒有「{char}」。")
        return
    for c, p in model.predict(char, top):
        print(f"  {char}{c}  {p:6.1%}  {'█' * round(p * 40)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chars", nargs="*", help="要查詢的字，可一次給多個")
    ap.add_argument("--model", default=str(Path(__file__).with_name("model.npz")))
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    if not Path(a.model).exists():
        sys.exit("找不到模型，請先執行 train.py。")
    model = CharMLP.load(a.model)
    if a.chars:
        for c in a.chars:
            print(f"「{c}」的下一個字：")
            show(model, c, a.top)
        return
    while True:
        try:
            c = input("第一個字：").strip()
        except EOFError:
            break
        if not c:
            break
        show(model, c, a.top)


if __name__ == "__main__":
    main()
