# MLP Next Char System

**基於多層感知器的中文下一字預測系統**

輸入一個中文字，預測**第二個字**是什麼，以及各有多少機率。模型是用 NumPy 實作的 MLP（多層感知器），沒有使用深度學習框架。

**▶ [開啟線上互動報告](https://jiarrr0820.github.io/mlp-next-char-system/)**：可以實際輸入字，並查看每一步的計算過程。

```
「今」的下一個字：
  今天   50.2%  ████████████████████
  今年   22.6%  █████████
  今日    5.5%  ██
  今晚    2.7%  █
```

## 模型架構

```mermaid
flowchart TD
  A["輸入一個字"] --> B["查字表，得到編號"]
  B --> C["Embedding，256 維向量"]
  C --> D["隱藏層 512，ReLU"]
  D --> E["預測向量，256 維"]
  E --> F["5,000 個字，各得一個分數"]
  F --> G["Softmax，變成機率"]
```

| 項目 | 設定 |
|---|---|
| 字表 | 最常見的 5,000 個漢字 |
| 參數 | 2,827,912 個 |
| 損失函數 | Cross Entropy |
| 優化器 | Adam，學習率由 0.008 逐步降低 |
| 訓練 | 5,907 步，約 4 分鐘（只用 CPU） |

## 成績

資料依出現次數隨機分成 80% 訓練、10% 驗證、10% 測試。對照組是直接數「某字後面接什麼」的統計表。

| 測試集 | 統計表 | MLP |
|---|---|---|
| Top-1 準確率 | 24.7% | 24.7% |
| Top-5 準確率 | 49.2% | 49.2% |
| Perplexity（越低越好） | 34.8 | 38.0 |

**怎麼解讀：** 只看一個字時，統計表就是理論上的最佳答案，MLP 只能逼近。Top-1 看起來低，是因為一個字後面本來就有很多種合理接法，例如「電」可以接影、話、子、視。

## 使用方法

需要 Python 3.10 以上。以下為 Windows PowerShell 指令。

```powershell
python -m pip install -r requirements.txt
python predict.py 今
```

直接執行 `python predict.py` 會進入互動模式。

### 重新訓練

先下載訓練資料，再訓練並產生報告頁：

```powershell
mkdir data
curl.exe -L -o data/essay.txt https://raw.githubusercontent.com/rime/rime-essay/master/essay.txt
python train.py
python build_report.py
```

報告頁會產生為 `report.html`。要更新線上版本，請用它取代 `index.html`。

## 檔案說明

| 檔案 | 用途 |
|---|---|
| `model.py` | MLP 模型：前向計算、反向傳播、預測、存取 |
| `train.py` | 整理資料、訓練、和統計表比較 |
| `predict.py` | 在終端機查詢機率 |
| `build_report.py` | 把模型、資料摘要與程式碼打包成報告頁 |
| `report_template.html` | 報告頁的版型 |
| `index.html` | 完成的互動報告，可離線開啟 |
| `model.npz`、`model.json` | 訓練好的權重、訓練設定與成績 |

## 訓練資料

使用開源輸入法 Rime 的繁體詞頻表 [rime-essay](https://github.com/rime/rime-essay)（LGPL-3.0）。

- 原始資料 442,530 行，20,614 個不同的漢字
- 長詞拆成相鄰兩字，例如「圖書館」→「圖書」「書館」
- 取最常見的 5,000 字，得到 274,860 種兩字組合，涵蓋 99.7% 的出現次數
- 「臺」統一成「台」

## 限制

- 只看一個字，不理解整句話的意思。
- 訓練和測試資料來自同一份詞頻表，成績不代表在一般文章上的表現。
- 若要勝過統計表，需要讓模型看到更多前文。

## AI 協助說明

本專案使用 Claude 協助開發。
