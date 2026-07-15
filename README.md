

https://github.com/user-attachments/assets/b8cde2c0-f81f-4e57-af73-d0904fced9d2





# 📄 Local RAG System with OpenVINO

**LLM に社内ドキュメントを読み込ませ、日本語で質問応答ができるローカル RAG システム**

IBM Consulting Advantage（ICA）経由の Claude をバックエンド LLM に使い、  
Embedding・Reranker は OpenVINO に変換したモデルをローカルで実行します。

---

## 🎯 何ができるか

`data/` フォルダに PDF・Word・テキストを置いて起動すると、  
日本語で質問に答えてくれます。

```
$ python main.py

ライブラリを読み込み中...（約2秒）
Embeddingモデルをロード中...（約1秒）
データフォルダを読み込み中...
保存済みインデックスをロード中...

準備完了。質問を入力してください（終了: exit または Ctrl+C）

質問: この文書の主人公はどんな人物ですか？
→ 良秀は本朝第一の絵師と自負する老人で、横柄・高慢な性格を持ちながら
  一人娘を溺愛するという複雑な人物です...
```

---

## 🏗️ システムアーキテクチャ

### クエリ実行フロー

```
ユーザーの質問
      │
      ▼
┌─────────────────────────────────────────────┐
│  【親層】サマリーインデックス                       │
│  各ドキュメントを LLM が要約 → ベクトル化         │
│  similarity_top_k=3 で関連ドキュメントを特定      │
└─────────────────────────────────────────────┘
      │  IndexNode(index_id) で子層へポインタ
      ▼
┌─────────────────────────────────────────────┐
│  【子層】HybridRetriever（遅延ロード）            │
│                                             │
│  ┌─────────────┐    ┌─────────────────┐    │
│  │ BM25 検索    │    │ Vector 検索      │    │
│  │（品番・固有名詞│    │（意味・言い換え   │    │
│  │  に強い）     │    │  に強い）         │    │
│  └──────┬──────┘    └────────┬────────┘    │
│          └─────────┬──────────┘             │
│                    ▼                        │
│           RRF（順位融合）                     │
│           重複排除（同一ソース）                │
└─────────────────────────────────────────────┘
      │  上位チャンクをそのまま渡す
      ▼
┌─────────────────────────────────────────────┐
│  【Reranker】BGE-Reranker（OpenVINO）          │
│  質問との関連度を精密に再スコアリング             │
│  上位 3 件に絞り込む                           │
└─────────────────────────────────────────────┘
      │  最終コンテキスト
      ▼
┌─────────────────────────────────────────────┐
│  【LLM 回答生成】Claude Sonnet（ICA 経由）       │
│  ストリーミング出力                             │
└─────────────────────────────────────────────┘
```

### インデックス構造（ストレージ）

```
storage/
├── summary/                    ← 親層：各ファイルの要約ベクトル
│   └── (LlamaIndex インデックス)
├── summary_cache.json          ← LLM 生成要約のキャッシュ（再実行コスト削減）
├── detail_<doc_id>/            ← 子層：各ファイルの詳細チャンク（遅延ロード）
│   └── (LlamaIndex インデックス)
└── ...
```

---

## 🔬 設計上の工夫・RAG への理解

単純な RAG（全文書を1つのインデックスにまとめる）で起きる問題と、  
それぞれをどう解決したかを説明します。

### 1. なぜ Hierarchical RAG（階層型検索）か

**問題:** 「マニュアルAに書いてあることを教えて」という質問に対して、  
ファイルをまたいだチャンクが混在すると、無関係なドキュメントのチャンクが  
上位にヒットしてしまう。

**解決:** 検索を2ステップに分ける。

1. まず **どのドキュメントが関連するか** を LLM 生成の要約で判定（親層）  
2. そのドキュメントの **どのチャンクが答えに近いか** を詳細検索（子層）

ドキュメントが増えても精度が劣化しにくい設計です。

### 2. なぜ Hybrid Search（BM25 + ベクトル + RRF）か

**問題:** ベクトル検索は「意味の近さ」で検索するため、  
「品番 B-2305」「エラーコード E-0042」のような**正確な文字列一致**が苦手です。

**解決:** BM25（キーワード検索）とベクトル検索の結果を  
RRF（Reciprocal Rank Fusion）で統合。

- **BM25 の強み:** 品番・型番・エラーコードなど固有名詞の一致
- **ベクトルの強み:** 「値段は？」→「価格は〜円」のような言い換え・同義語

`rrf_score = Σ 1 / (k + rank_i)` で両者の順位を無次元スコアに変換して融合します。

### 3. なぜ Reranker か

**問題:** BM25/ベクトル検索はドキュメント単体のスコアで順位付けするため、  
「質問との組み合わせでどれだけ関連するか」を考慮できません。

**解決:** Cross-Encoder（BGE-Reranker）で  
`(質問, チャンク)` のペアをまとめて評価し直します。  
Bi-Encoder（Embedding）より精度が高い代わりに計算コストが高いため、  
Hybrid Search で絞り込んだ上位候補にのみ適用します。

### 4. なぜ OpenVINO 軽量化（torch / transformers 不要）か

**問題:** HuggingFace の `transformers` を使うと初回インポートに数十秒かかり、  
`torch` の依存関係が環境を重くします。

**解決:** `optimum-intel` で ONNX → OpenVINO 形式に変換し、  
`tokenizers`（Rust バイナリ）+ `openvino` だけで推論を実行。

| コンポーネント | 従来の方法 | 本システム |
|---|---|---|
| Embedding ロード | `transformers` (約60秒) | OpenVINO (約1秒) |
| Reranker ロード | `sentence-transformers` (約30秒) | OpenVINO (約1秒) |
| 依存関係 | torch, transformers, ... | openvino, tokenizers のみ |

### 5. LLM 生成要約のキャッシュ

`summary_cache.json` に各ドキュメントの要約を保存し、  
2回目以降の起動では LLM を呼ばずにキャッシュを使います。  
新規ファイルを追加した場合のみ差分インデックス構築が走ります。

### 6. LazyRetrieverDict による遅延ロード

子層のインデックスは `__getitem__` が呼ばれた時点で初めてロードします。  
110 件以上あるインデックスを起動時に全件ロードしないため、  
クエリに関係のないドキュメントはディスクアクセスが発生しません。

---

## 📁 ファイル構成

```
.
├── main.py              # メインスクリプト（RAG パイプライン全体）
├── ov_embedding.py      # 軽量 OpenVINO Embedding（torch 不要）
├── ov_reranker.py       # 軽量 OpenVINO Reranker（sentence-transformers 不要）
├── convert_model.py     # Embedding モデルの OpenVINO 変換スクリプト（初回のみ）
├── requirements.txt     # 依存パッケージ一覧
├── .env.example         # 環境変数テンプレート
└── data/
    └── sample.txt       # サンプルドキュメント（芥川龍之介「地獄変」）
```

### 実行時に自動生成されるフォルダ（Git 管理外）

```
├── paraphrase_ov/       # convert_model.py で生成する Embedding モデル
├── ov_bge_reranker_int8/# 別途変換する Reranker モデル
├── ov_cache/            # GPU コンパイルキャッシュ
└── storage/             # LlamaIndex インデックスキャッシュ
```

---

## 🚀 セットアップ

### 前提条件

- Python 3.10 以上
- Intel GPU または CPU（OpenVINO が対応する環境）
- IBM Consulting Advantage（ICA）の API キー

### 手順

**1. リポジトリのクローン**

```bash
git clone <repository-url>
cd <repository-name>
```

**2. 仮想環境の作成と依存パッケージのインストール**

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**3. 環境変数の設定**

```bash
cp .env.example .env
```

`.env` を開いて `ICA_BASE_URL` と `ICA_API_KEY` に実際の値を入力してください。

**4. Embedding モデルの変換（初回のみ）**

```bash
python convert_model.py
```

`paraphrase_ov/` フォルダが生成されます（HuggingFace からダウンロード・変換）。

**5. Reranker モデルの配置**

`ov_bge_reranker_int8/` フォルダに以下のファイルを配置してください：

```
ov_bge_reranker_int8/
├── openvino_model.xml
├── openvino_model.bin
├── tokenizer.json
└── (その他 config ファイル)
```

> BAAI/bge-reranker-base を optimum-intel で変換することで生成できます。

**6. ドキュメントの配置**

`data/` フォルダに質問したいドキュメントを置きます（PDF・docx・txt 対応）。

**7. 起動**

```bash
python main.py
```

初回起動時はインデックス構築のため数分かかります（LLM による要約生成を含む）。  
2回目以降はキャッシュを使うため数秒で起動します。

---

## ⚙️ 主要パラメータ

| パラメータ | 場所 | デフォルト値 | 説明 |
|---|---|---|---|
| `similarity_top_k` | `main.py` L617 | 2 | 親層で取得するドキュメント数 |
| `similarity_top_k` | `LazyRetrieverDict` | 10 | 子層の Hybrid Search 候補数 |
| `bm25_top_k` | `HybridRetriever` | 10 | BM25 候補数 |
| `rrf_k` | `HybridRetriever` | 60 | RRF の定数（Cormack et al. 2009 推奨値） |
| `top_n` | `OVReranker` | 3 | Reranker 後に残すチャンク数 |
| `chunk_size` | `build_detail_indexes` | 512 | 子層チャンクのトークン数 |

---

## 🛠️ デバッグ

`main.py` の以下の行をコメントアウト解除すると、  
各処理フェーズの所要時間が出力されます。

```python
# --- デバッグ用: ボトルネック計測 (有効化する場合はコメントアウトを外す) ---
# from llama_index.core.callbacks import CallbackManager, LlamaDebugHandler
# llama_debug = LlamaDebugHandler(print_trace_on_end=True)
# Settings.callback_manager = CallbackManager([llama_debug])
```

---

## 🔍 起動速度の調査・改善ログ

実運用中に気になった点を計測・調査した記録。

### 問題①：初回起動が 78 秒かかっていた

`"ライブラリ読み込み完了 (78.5s)"` と表示されており異常に遅かった。

**調査過程：**

- `llama_index`, `openvino`, `ov_embedding` など各パッケージを単体で `import` して計測したところ合計は約 10 秒
- `diagnose.py` を作って一括計測したところ全ステップ合計でも約 22 秒
- コードは同じなのに `main.py` だけ遅い理由がわからなかった

**原因：** VS Code の **Code Runner 拡張**が実行ボタン（▶）押下時に `main.py` をそのまま実行せず、`tempCodeRunnerFile.py` という一時ファイルに内容をコピーして実行していた。この一時ファイルにはコメントアウトしたはずのデバッグコードが有効のまま残っており、`LlamaDebugHandler` の import が追加の重いモジュールを引き込んでいた。

**対策：** VS Code の `settings.json` に以下を追加し、Code Runner が元ファイルを直接実行するよう設定。

```json
"code-runner.executorMap": {
    "python": "python $fullFileName"
}
```

これにより `tempCodeRunnerFile.py` が生成されなくなり、**78 秒 → 約 14 秒**（通常の起動時間）に改善。

---

### 問題②：差分なし起動でも毎回 30 秒近くかかっていた

インデックスが全て構築済みで差分がない場合でも、起動のたびに `data/` フォルダの全 112 ファイルを `SimpleDirectoryReader` で読み込んでいた（差分チェックのために内容が必要だったため）。

**改善：** `os.scandir` でファイルパス一覧だけを取得し、`summary_cache.json` のキーと比較することで差分チェックを行うよう変更。新規ファイルがない場合は `SimpleDirectoryReader` を完全スキップ。

- 変更前：毎回 **約 30 秒**（112 ファイルの内容読み込み）
- 変更後：差分なし時 **約 1 秒**（ファイルパスの列挙のみ）

なお `SimpleDirectoryReader` の `doc_id` は `絶対パス_part_N`（PDF のページ分割による）形式のため、`_part_N` サフィックスを除去してから比較している。

---

### 問題③：LLM 応答に 25 秒かかる

Reranker 後に最大 6〜9 チャンクが Claude Sonnet に渡るため、入力トークンが多い。加えて接続先が `api.nextgen-beta.ica.ibm.com`（beta 環境）のため遅延が大きい。

**対応：** 親層の `similarity_top_k` を `3 → 2` に変更し、LLM へ渡すチャンクを最大 9 → 6 に削減。beta 環境の遅延自体は変えられないためこれ以上の改善は現状困難。

---

## 📦 主要依存ライブラリ

| ライブラリ | 用途 |
|---|---|
| `llama-index-core` | RAG パイプライン全体（インデックス・検索・生成） |
| `llama-index-llms-openai-like` | ICA（OpenAI 互換エンドポイント）への接続 |
| `openvino` | Embedding・Reranker モデルの高速推論 |
| `tokenizers` | Rust 実装のトークナイザー（transformers 不要） |
| `rank_bm25` | BM25 キーワード検索 |
| `pymupdf` | PDF テキスト抽出 |
| `python-dotenv` | `.env` ファイルの読み込み |

---

## 📄 ライセンス

MIT License

---

*このシステムは LlamaIndex の公式ドキュメントと各種技術記事を参考に構築しました。*
