# Breeze-Rerank-RAG-Example

一個 **End-to-End** 的 RAG（Retrieval-Augmented Generation）完整範例，從文件載入、向量化、語意重排序到 LLM 生成，所有步驟皆可在單一 Notebook 中執行。替換文件與 Prompt 即可套用到不同主題情境。

> 本範例以「台灣租屋法規諮詢」作為示範主題，實際應用時可替換為任何領域的文件。

## 架構總覽

1. **Vector Retrieval (k=50)** — 使用 ChromaDB + GPT4All Embeddings 從向量資料庫檢索相關文件片段
2. **Cross-Encoder Rerank (top 5)** — 透過多語系 Cross-Encoder 模型（基於 MiniLM 架構，使用 mMARCO 多語言檢索資料集訓練）對檢索結果進行語意重排序，篩選最相關的 5 筆
3. **LLM Generation** — 將篩選後的文件與使用者問題組合成 Prompt，由 Breeze-7B (GGUF 4-bit) 串流生成回答

> **為什麼需要 Re-rank？**
> 一般 RAG 僅靠向量相似度（Embedding）檢索文件，但 Embedding 是將 query 和 document **分開**編碼再比較距離，對語意的理解較粗糙，容易把「看起來相關但實際不相關」的片段排在前面。Cross-Encoder Rerank 則是將 query 和 document **同時**輸入模型，語意理解更精準，但速度較慢。因此本範例採用**兩階段檢索**：先用向量檢索快速撈出 10 筆候選，再用 Cross-Encoder 精確重排序取 top 3，兼顧速度與品質。

## 專案結構

```
Breeze-Rerank-RAG-Example/
├── RAG.ipynb                  # 主要 Notebook（End-to-End 流程）
├── documents/                 # 放置你的 PDF 文件（可替換主題）
│   └── 租賃住宅市場發展及管理條例.pdf
├── breeze_model/              # Breeze-7B 量化模型（GGUF）
│   └── breeze-7b-instruct-v1_0-q4_k_m.gguf
├── reranker_model/            # Cross-Encoder Reranker 模型
│   └── (從 HuggingFace 下載的模型檔案)
├── GPT_db/                    # ChromaDB 向量資料庫（自動生成）
└── README.md
```

## 核心元件

| 元件 | 模型 / 套件 | 說明 |
|------|---------|------|
| **LLM** | [Breeze-7B-Instruct](https://huggingface.co/MediaTek-Research/Breeze-7B-Instruct-v1_0) (Q4_K_M) | 聯發科研究院開發，針對繁體中文優化 |
| **Embedding** | GPT4All Embeddings | 輕量級向量嵌入模型 |
| **Reranker** | [mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) | 多語系 Cross-Encoder，提升檢索精準度 |
| **Vector DB** | ChromaDB | 向量資料庫，支援持久化儲存 |
| **框架** | LangChain | LLM 應用開發框架 |

## 快速開始

### 環境需求

- Python 3.10+
- NVIDIA GPU（建議 6GB VRAM 以上）
- CUDA 12.1

### 安裝

```
pip install langchain langchain-community langchain-chroma chromadb
pip install sentence-transformers pypdf pymupdf
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install llama-cpp-python  # 需配合 CUDA 版本安裝
```

> **llama-cpp-python 安裝提示：** 若需 GPU 加速，請參考 [llama-cpp-python 官方文件](https://github.com/abetlen/llama-cpp-python) 安裝對應 CUDA 版本。

### 下載模型

從 Hugging Face 下載以下模型（瀏覽器直接下載較快）：

**Breeze-7B LLM：**
1. 前往 [Breeze-7B-Instruct GGUF](https://huggingface.co/MediaTek-Research/Breeze-7B-Instruct-v1_0-GGUF) 頁面
2. 下載 `breeze-7b-instruct-v1_0-q4_k_m.gguf`（約 4.5GB）
3. 將檔案放入 `breeze_model/` 資料夾

**Cross-Encoder Reranker：**
1. 前往 [mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) 頁面
2. 下載以下檔案：`config.json`、`model.safetensors`、`sentencepiece.bpe.model`、`special_tokens_map.json`、`tokenizer.json`、`tokenizer_config.json`
3. 將檔案放入 `reranker_model/` 資料夾

### 執行

開啟 `RAG.ipynb`，依序執行每個 Cell 即可完成整個 RAG 流程。

## 如何替換主題

本範例設計為**主題無關（Topic-Agnostic）**，只需三個步驟即可套用到不同情境：

### Step 1 — 替換文件

將你的 PDF 文件放入 `documents/` 資料夾，並刪除原有的範例文件與 `GPT_db/` 資料夾（重新建立向量資料庫）。

### Step 2 — 調整 System Prompt

修改 Notebook 中的 System Prompt，讓 LLM 扮演你所需的領域角色。例如：

```
# 原始（租屋法規諮詢）
你是一個專業的台灣租屋法規諮詢 AI...

# 替換範例（醫療衛教）
你是一個專業的醫療衛教諮詢 AI，根據提供的衛教文件回答使用者問題...

# 替換範例（企業內部知識庫）
你是公司的內部知識庫助手，根據提供的內部文件協助員工查詢相關規範...
```

### Step 3 — 微調參數（選用）

根據文件特性調整以下參數：

| 參數 | 預設值 | 說明 |
|------|-------|------|
| `chunk_size` | 500 | 文件切分大小（字元數） |
| `chunk_overlap` | 150 | 切分重疊區間 |
| Retrieval `k` | 50 | 初步檢索數量 |
| Rerank `top_n` | 5 | 重排序後保留數量 |
| `temperature` | 0.01 | 生成溫度（越低越確定性） |
| `max_tokens` | 1024 | 最大生成長度 |

## 適用情境

替換文件與 Prompt 後，可應用於：

- 法規諮詢（勞基法、消保法、個資法等）
- 企業內部知識庫 Q&A
- 醫療衛教文件查詢
- 產品技術文件客服
- 學術論文問答系統
- 政府公開資料查詢

## 技術細節

- **記憶體優化：** 嵌入完成後釋放 PDF 原始資料，減少記憶體佔用
- **對話歷史：** 保留最近 3 輪對話，平衡上下文與 Token 用量
- **串流輸出：** 支援即時逐字輸出，提升使用體驗
- **自動偵測：** 若向量資料庫已存在則跳過重複建立，加速啟動

## License

Apache 2.0
