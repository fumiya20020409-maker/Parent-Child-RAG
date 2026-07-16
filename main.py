import os
import sys
import io
# 標準出力・標準エラーを UTF-8 に統一（Windows での文字化け対策）
if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")
if isinstance(sys.stderr, io.TextIOWrapper):
    sys.stderr.reconfigure(encoding="utf-8")
# Hugging Face のオンラインアクセスを完全に無効化（ローカルキャッシュのみ使用）
os.environ["HF_HUB_OFFLINE"] = "1"

from typing import cast
import json
import re
import time as _time

print("ライブラリを読み込み中...", flush=True)
_import_start = _time.time()

from dotenv import load_dotenv
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
    load_index_from_storage,
    PromptTemplate,
)
from llama_index.core.base.response.schema import StreamingResponse
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import Document, IndexNode, NodeRelationship, NodeWithScore, QueryBundle, RelatedNodeInfo
from llama_index.core.retrievers import RecursiveRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.llms.openai_like import OpenAILike
from rank_bm25 import BM25Okapi
from ov_embedding import FastOVEmbedding   # optimum.intel/torch 不要の軽量版
from ov_reranker import FastOVReranker     # sentence_transformers/torch 不要の軽量版
print(f"ライブラリ読み込み完了 ({_time.time() - _import_start:.1f}s)", flush=True)

# 1. .envファイルの読み込み
load_dotenv()

# 2. ICAの接続情報を環境変数から取得
ica_base_url = os.getenv("ICA_BASE_URL", "")
ica_api_key = os.getenv("ICA_API_KEY", "")

# =========================================================================
# 3. 回答生成モデルの設定
#    - メインLLM (Settings.llm)  : SYNTHESIZE（最終回答）用 高精度モデル
#    - 子QE用LLM (_CHILD_QE_LLM) : 子クエリエンジン用 軽量・高速モデル
# =========================================================================

# キャッシュ対象となる静的なシステムプロンプト。
# Sub-Task 4 の cache_control でも同じ内容を参照するため定数化する。
_SYSTEM_PROMPT = (
    "あなたは日本語ドキュメント検索専門のアシスタントです。"
    "提供されたコンテキスト情報のみを根拠として、質問に対して正確・簡潔に日本語で答えてください。"
    "コンテキストに記載がない情報は「記載がありません」と答えてください。"
).strip()

# SYNTHESIZE（最終回答生成）用：高精度モデル
Settings.llm = OpenAILike(
    api_base=f"{ica_base_url}/chat-models",
    api_key=ica_api_key,
    model="claude-sonnet-4-6",
    context_window=200000,
    is_chat_model=True,
    is_function_calling_model=False,
    timeout=120,  # 120秒で諦めてエラーにする（リトライロジックに委ねる）
    system_prompt=_SYSTEM_PROMPT,
)


# =========================================================================
# 4. 埋め込み（Embedding）モデルの設定（OpenVINO による CPU 最適化）
# =========================================================================
_OV_MODEL_DIR = "./paraphrase_ov"
if not os.path.exists(_OV_MODEL_DIR):
    raise FileNotFoundError(
        f"OpenVINO モデルが見つかりません: {_OV_MODEL_DIR}\n"
        "先に変換スクリプトを実行してください:\n"
        "  python convert_model.py"
    )

print("Embeddingモデルをロード中...", flush=True)
_embed_start = _time.time()
Settings.embed_model = FastOVEmbedding(
    model_id_or_path=_OV_MODEL_DIR,
    device="GPU",
    ov_cache_dir="./ov_cache",
)
print(f"Embeddingモデル ロード完了 ({_time.time() - _embed_start:.1f}s)", flush=True)

# --- デバッグ用: ボトルネック計測 (有効化する場合はコメントアウトを外す) ---
# from llama_index.core.callbacks import CallbackManager, LlamaDebugHandler
# llama_debug = LlamaDebugHandler(print_trace_on_end=True)
# Settings.callback_manager = CallbackManager([llama_debug])

# =========================================================================
# 5. 定数
# =========================================================================
PERSIST_DIR = "./storage"
SUMMARY_CACHE_PATH = os.path.join(PERSIST_DIR, "summary_cache.json")


# =========================================================================
# 6a. HybridRetriever: BM25 + ベクトル検索を RRF で融合するカスタム Retriever
#
# 動作フロー:
#   1. VectorRetriever で上位 bm25_top_k 件を取得
#   2. BM25Okapi で上位 bm25_top_k 件を取得
#   3. 両者を RRF (Reciprocal Rank Fusion, k=60) でスコア合算
#   4. スコア降順にソートし、source_id で重複排除（Dedup）
#   5. ユニークな source_id のチャンクのみ similarity_top_k 件を返す
#
# Dedup の根拠:
#   LlamaIndex が自動付与する relationships["1"] が SOURCE リレーション。
#   SOURCE.node_id = 元ドキュメントID（ファイルパスベース）を重複キーとして使用。
#   同一ファイルから複数チャンクが選ばれた場合、最高スコアの1件のみ採用。
# =========================================================================
class HybridRetriever(BaseRetriever):
    """
    BM25 + ベクトル検索を RRF で融合し、source_id Dedup 後の上位チャンクを返す。
    LazyRetrieverDict.__getitem__() から生成される。
    """

    def __init__(
        self,
        vector_retriever: BaseRetriever,
        nodes: list,
        similarity_top_k: int = 10,  # Reranker 前の候補数（top_n=5 に絞り込まれる）
        bm25_top_k: int = 10,
        rrf_k: int = 60,
    ) -> None:
        self._vector_retriever = vector_retriever
        self._similarity_top_k = similarity_top_k
        self._bm25_top_k = bm25_top_k
        self._rrf_k = rrf_k
        # BM25 コーパスを構築（ノードのテキストをトークナイズ）
        self._nodes = nodes
        tokenized = [self._tokenize(n.get_content()) for n in nodes]
        self._bm25 = BM25Okapi(tokenized)
        super().__init__()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """半角・全角スペース、句読点で分割して小文字化するシンプルなトークナイザ。"""
        return re.split(r"[\s\u3000\u3001\u3002\uff0c\uff0e]+", text.lower().strip())

    @staticmethod
    def _get_source_id(node_with_score: NodeWithScore) -> str:
        """SOURCE リレーション（relationships["1"]）から元ドキュメントIDを取得する。
        存在しない場合は node_id 自体をフォールバックとして使用。"""
        rel = node_with_score.node.relationships.get(NodeRelationship.SOURCE)
        if isinstance(rel, RelatedNodeInfo):
            return rel.node_id
        return node_with_score.node.node_id

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        # ① ベクトル検索
        vec_results: list[NodeWithScore] = self._vector_retriever.retrieve(query_bundle)

        # ② BM25 検索
        query_tokens = self._tokenize(query_bundle.query_str)
        bm25_scores = self._bm25.get_scores(query_tokens)
        # スコア上位 bm25_top_k 件のインデックスを取得
        top_indices = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[: self._bm25_top_k]
        bm25_results: list[NodeWithScore] = [
            NodeWithScore(node=self._nodes[i], score=float(bm25_scores[i]))
            for i in top_indices
        ]

        # ③ RRF スコア計算
        # node_id → RRF 累積スコア, node_id → NodeWithScore のマッピング
        rrf_scores: dict[str, float] = {}
        node_map: dict[str, NodeWithScore] = {}

        for rank, nws in enumerate(vec_results, start=1):
            nid = nws.node.node_id
            rrf_scores[nid] = rrf_scores.get(nid, 0.0) + 1.0 / (self._rrf_k + rank)
            node_map[nid] = nws

        for rank, nws in enumerate(bm25_results, start=1):
            nid = nws.node.node_id
            rrf_scores[nid] = rrf_scores.get(nid, 0.0) + 1.0 / (self._rrf_k + rank)
            if nid not in node_map:
                node_map[nid] = nws

        # ④ RRF スコア降順でソート
        sorted_ids = sorted(rrf_scores, key=lambda nid: rrf_scores[nid], reverse=True)

        # ⑤ source_id Dedup: 同一ファイルから複数チャンクが選ばれた場合、最高スコアの1件のみ採用
        seen_sources: set[str] = set()
        results: list[NodeWithScore] = []
        for nid in sorted_ids:
            nws = node_map[nid]
            source_id = self._get_source_id(nws)
            if source_id in seen_sources:
                continue
            seen_sources.add(source_id)
            results.append(NodeWithScore(node=nws.node, score=rrf_scores[nid]))
            if len(results) >= self._similarity_top_k:
                break

        return results



# =========================================================================
# 6b. OVReranker: FastOVReranker を LlamaIndex node_postprocessors に統合する Postprocessor
#
# 配置: HybridRetriever の直後（node_postprocessors として QueryEngine に渡す）
#
# 動作フロー:
#   1. HybridRetriever から渡された候補チャンク（top_k=10）を受け取る
#   2. (クエリ, チャンク) ペアを FastOVReranker に一括投入（OpenVINO GPU 推論）
#   3. 再スコアリング後に降順ソート
#   4. top_n 件（デフォルト3）を返す
#
# モデルパス: RERANKER_MODEL_PATH 環境変数で切り替え可能（デフォルト: ov_bge_reranker/）
# =========================================================================
_RERANKER_MODEL_PATH = os.getenv("RERANKER_MODEL_PATH", "ov_bge_reranker")

print(f"Rerankerモデルをロード中: {_RERANKER_MODEL_PATH} ...", flush=True)
_reranker_load_start = _time.time()
_ov_reranker = FastOVReranker(
    _RERANKER_MODEL_PATH,
    device="GPU",
    max_length=256,
    ov_cache_dir="ov_cache",
)
print(f"Rerankerロード完了 ({_time.time() - _reranker_load_start:.1f}s)", flush=True)


class OVReranker(BaseNodePostprocessor):
    """
    FastOVReranker（OpenVINO）でノードを再スコアリングし、上位 top_n 件を返す。
    RetrieverQueryEngine の node_postprocessors に渡して使う。
    torch / transformers / sentence_transformers 不要。
    """

    def __init__(self, top_n: int = 3) -> None:
        super().__init__()
        self._top_n = top_n

    @classmethod
    def class_name(cls) -> str:
        return "OVReranker"

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> list[NodeWithScore]:
        if not nodes or query_bundle is None:
            return nodes

        query_str = query_bundle.query_str
        pairs = [(query_str, nws.node.get_content()) for nws in nodes]

        # FastOVReranker で一括スコアリング（OpenVINO GPU 推論）
        scores: list[float] = _ov_reranker.predict(pairs)

        # スコアを NodeWithScore に反映してソート
        reranked = sorted(
            [NodeWithScore(node=nws.node, score=float(s)) for nws, s in zip(nodes, scores)],
            key=lambda x: x.score or 0.0,
            reverse=True,
        )
        return reranked[: self._top_n]



# =========================================================================
# 6a. LazyRetrieverDict: キーが要求された時点で初めてインデックスをロードする辞書
#
# 起動時に全件ロードする代わりに、RecursiveRetriever から特定の doc_id が
# 要求されたタイミングで該当インデックスだけをロードしてキャッシュする。
# QueryEngine（LLM中間回答生成）ではなく Retriever（生チャンク返却）を返す。
# =========================================================================
class LazyRetrieverDict(dict):
    """
    {doc_id: retriever} の辞書として振る舞い、
    __getitem__ が呼ばれた時点で初めて対応するインデックスをロードする。
    生チャンクテキストをそのまま SYNTHESIZE に渡すため、LLM 呼び出しは行わない。
    """

    def __init__(self, persist_base: str):
        self.persist_base = persist_base
        super().__init__()

    def __bool__(self):
        # 空状態でも truthy にする（RecursiveRetriever の `or {}` で捨てられないように）
        return True

    def __contains__(self, key):
        # RecursiveRetriever が "key in dict" でチェックする場合に対応
        # ディレクトリが存在するキーは「含まれる」と見なす
        if super().__contains__(key):
            return True
        safe_id = re.sub(r"[^\w]", "_", key)
        detail_dir = os.path.join(self.persist_base, f"detail_{safe_id}")
        return os.path.exists(detail_dir)

    def __getitem__(self, key):
        # キャッシュ済みならそのまま返す
        if super().__contains__(key):
            return super().__getitem__(key)
        # 未ロードなら detail ディレクトリからロードしてキャッシュ
        safe_id = re.sub(r"[^\w]", "_", key)
        detail_dir = os.path.join(self.persist_base, f"detail_{safe_id}")
        if not os.path.exists(detail_dir):
            raise KeyError(f"Index for '{key}' not found at {detail_dir}")
        storage_context = StorageContext.from_defaults(persist_dir=detail_dir)
        detail_index = load_index_from_storage(storage_context)
        # ハイブリッド検索: BM25 + ベクトルを RRF で融合し source_id Dedup して返す
        nodes = list(detail_index.docstore.docs.values())
        vector_ret = detail_index.as_retriever(similarity_top_k=10)
        retriever = HybridRetriever(vector_retriever=vector_ret, nodes=nodes)
        super().__setitem__(key, retriever)
        return retriever

    def get(self, key, default=None):
        # dict.get() はデフォルト実装が __getitem__ を呼ばないためオーバーライドが必要
        try:
            return self[key]
        except KeyError:
            return default


# =========================================================================
# 6. 子層：ドキュメントごとの詳細インデックスを構築・永続化
#
# 処理フロー（直列）:
#   親層(IndexNode) → このファイルが関係ありそう → 子層(詳細インデックス)へ潜る
#
# 各ファイルに対して ./storage/detail_{safe_id}/ に個別の VectorStoreIndex を保存。
# 2回目以降はロードのみ行い、再ベクトル化をスキップする。
#
# ④ チャンクサイズを 512 トークンに明示指定することで、ピンポイントな検索精度を向上。
# =========================================================================
def build_detail_indexes(documents, persist_base: str) -> None:
    """
    ファイル1件ずつ詳細 VectorStoreIndex を作成・永続化する。
    実際の Retriever は LazyRetrieverDict が必要に応じてロードするため、ここでは返さない。
    """
    for doc in documents:
        # doc_id（例: "data/sample.txt"）をディレクトリ名として安全な文字列に変換
        safe_id = re.sub(r"[^\w]", "_", doc.doc_id)
        detail_dir = os.path.join(persist_base, f"detail_{safe_id}")

        if os.path.exists(detail_dir):
            # 2回目以降: すでに永続化済みのためスキップ
            continue

        # 初回: チャンクサイズ 512 で細かく分割してインデックスを作成・永続化
        prev_chunk_size = Settings.chunk_size
        Settings.chunk_size = 512
        detail_index = VectorStoreIndex.from_documents([doc])
        Settings.chunk_size = prev_chunk_size
        detail_index.storage_context.persist(persist_dir=detail_dir)


# =========================================================================
# 7. サマリー生成（LLMによる要約 + キャッシュ）
#
# IndexNode の text に入れる「このファイルの要約」を LLM で生成する。
# 再実行時の LLM 呼び出しコストを抑えるため、結果を JSON にキャッシュする。
# =========================================================================

# サマリー生成プロンプトの静的プレフィックス。
# 動的な doc.text とは分離し、.strip() で空白を規格化することで
# キャッシュミスを防ぐ。
_SUMMARY_PROMPT_PREFIX = (
    "# 役割\n"
    "あなたは高度な検索システム（RAG）のインデックス構築を最適化する専門AIアシスタントです。\n"
    "提供されたテキスト（親ノード）を、ベクトル検索およびハイブリッド検索で最もヒットしやすくなるように、情報密度を最大化した「検索用要約」に変換してください。\n"
    "\n"
    "# 要約のルール\n"
    "1. **重要な詳細を保持する**:\n"
    "   - 固有名詞、専門用語、システム名、具体的な数値（日付、金額、バージョン、パーセンテージなど）を省略せず、必ず要約に含めてください。\n"
    "2. **抽象化・一般化しすぎない**:\n"
    "   - 「この文書は〜について説明しています」といった無駄な紹介文（メタな説明）は不要です。すぐに具体的な事実や内容から書き始めてください。\n"
    "3. **簡潔さと情報密度**:\n"
    "   - 不要な修飾語を排除し、事実ベースで端的に説明してください。\n"
    "4. **文字数**:\n"
    "   - 200字〜300字程度を目安にまとめてください。\n"
    "\n"
    "# 出力（日本語で直接出力してください）\n"
).strip()


def generate_summary(doc, cache_path: str) -> str:
    """
    doc のサマリーテキストを返す。
    キャッシュが存在すればそれを使い、なければ LLM で生成してキャッシュに保存する。
    400/500 エラー（ICAレートリミット・一時障害）は指数バックオフで最大5回リトライする。
    """
    import time

    # キャッシュファイルをロード（なければ空辞書）
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cache: dict = json.load(f)
    else:
        cache = {}

    # キャッシュヒット
    if doc.doc_id in cache:
        return cache[doc.doc_id]

    # 静的プレフィックス + 動的な入力テキストを結合
    prompt = _SUMMARY_PROMPT_PREFIX + "\n\n# 入力テキスト\n" + doc.text[:3000].strip()

    # 400/500 エラー時は指数バックオフでリトライ（最大5回）
    # ICA は過負荷時に 400/500 を返すため両方を対象にする
    summary = ""
    max_attempts = 5
    for attempt in range(max_attempts):
        try:
            response = Settings.llm.complete(prompt)
            summary = response.text.strip()
            break
        except Exception as e:
            err = str(e)
            is_retryable = "400" in err or "500" in err
            if is_retryable and attempt < max_attempts - 1:
                wait = 60 * (2 ** attempt)  # 60 → 120 → 240 → 480 秒
                print(f"ICAエラー検出（試行 {attempt + 1}/{max_attempts}）。{wait}秒待機してリトライ...")
                time.sleep(wait)
            else:
                raise

    # キャッシュに保存
    cache[doc.doc_id] = summary
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

    return summary


# =========================================================================
# 8. 親層：IndexNode リスト＋サマリー VectorStoreIndex を構築
#
# IndexNode は「このノードの詳細は子インデックスにある」というポインタ。
#   text    = LLM が生成したそのファイルの要約
#   index_id = 子インデックスを引く辞書のキー（doc.doc_id と一致させる）
#
# ./storage/summary/ に永続化し、2回目以降はロードして再利用する。
# =========================================================================
def build_summary_index(documents, persist_base: str) -> VectorStoreIndex:
    """
    IndexNode のリストからサマリー VectorStoreIndex を構築して返す。
    """
    summary_dir = os.path.join(persist_base, "summary")

    if os.path.exists(summary_dir):
        # 2回目以降: 保存済みサマリーインデックスをロード
        storage_context = StorageContext.from_defaults(persist_dir=summary_dir)
        summary_index = cast(VectorStoreIndex, load_index_from_storage(storage_context))
    else:
        # 初回: 各ファイルのサマリーを生成して IndexNode を作成
        nodes = []
        for doc in documents:
            summary = generate_summary(doc, SUMMARY_CACHE_PATH)
            nodes.append(IndexNode(text=summary, index_id=doc.doc_id))

        summary_index = VectorStoreIndex(nodes)
        summary_index.storage_context.persist(persist_dir=summary_dir)

    return summary_index


# =========================================================================
# 9. ドキュメント読み込み
#
# ③ PDF 等のファイルはページ単位で複数の Document に分割される場合がある。
#    filename_as_id=True を指定しているため doc_id はファイルパスになるが、
#    ページごとに別オブジェクトになっているケースに備え、同一 doc_id を持つ
#    Document のテキストを結合してファイル単位に統合する。
# =========================================================================
def merge_documents_by_file(docs: list[Document]) -> list[Document]:
    """
    同一ファイル（同一 doc_id）の Document をテキスト結合して1件にまとめる。
    ページ番号などのメタデータは先頭ページのものを採用する。
    """
    texts: dict[str, list[str]] = {}
    meta: dict[str, dict] = {}
    for doc in docs:
        if doc.doc_id not in texts:
            texts[doc.doc_id] = []
            meta[doc.doc_id] = doc.metadata
        texts[doc.doc_id].append(doc.text)
    return [
        Document(text="\n".join(parts), doc_id=fid, metadata=meta[fid])
        for fid, parts in texts.items()
    ]


# =========================================================================
# 10. 子層・親層のインデックスを構築
#
# 検索の流れ（直列）:
#   ① 親層(サマリー VectorStoreIndex) で質問に近い IndexNode を最大2件選ぶ
#   ② IndexNode の index_id をキーに query_engine_dict を引いて子層へ潜る
#   ③ 子層(詳細 VectorStoreIndex) の詳細チャンクから回答を生成する
#
# ★ 差分検知: summary インデックスが存在する場合は、ファイルパス一覧だけを
#    os.scandir で取得して summary_cache.json と比較する（ファイル内容は読まない）。
#    新規ファイルがなければ SimpleDirectoryReader を完全スキップして高速起動する。
# =========================================================================
_summary_dir = os.path.join(PERSIST_DIR, "summary")


def _scan_data_file_ids(data_dir: str = "data") -> set[str]:
    """
    data/ 配下のファイルの絶対パスセットを返す。
    SimpleDirectoryReader の doc_id は「絶対パス_part_N」形式になるため、
    キャッシュキーの先頭がこのパスと一致するかで新規ファイルを判定する。
    ファイル内容は一切読まない。
    """
    result = set()
    for entry in os.scandir(data_dir):
        if entry.is_file():
            result.add(os.path.abspath(entry.path))
    return result


# summary_cache.json に登録済みの doc_id セットを取得
if os.path.exists(SUMMARY_CACHE_PATH):
    with open(SUMMARY_CACHE_PATH, "r", encoding="utf-8") as f:
        _existing_cache: dict = json.load(f)
    _indexed_ids = set(_existing_cache.keys())
else:
    _existing_cache = {}
    _indexed_ids = set()

if not os.path.exists(_summary_dir):
    # 初回: ファイル内容を読んでインデックス化
    print("データフォルダを読み込み中...", flush=True)
    _load_start = _time.time()
    all_documents = merge_documents_by_file(
        SimpleDirectoryReader("data", filename_as_id=True).load_data()
    )
    print(f"  {len(all_documents)} 件のファイルを読み込みました ({_time.time() - _load_start:.1f}s)", flush=True)

    print("初回起動: インデックスを構築します（初回のみ時間がかかります）", flush=True)
    _idx_start = _time.time()
    for doc in all_documents:
        print(f"  [詳細インデックス構築] {os.path.basename(doc.doc_id)}", flush=True)
    build_detail_indexes(all_documents, PERSIST_DIR)
    print(f"  詳細インデックス完了 ({_time.time() - _idx_start:.1f}s)", flush=True)
    print("  サマリーインデックスを構築中...", flush=True)
    _sum_start = _time.time()
    summary_index = build_summary_index(all_documents, PERSIST_DIR)
    print(f"  サマリーインデックス完了 ({_time.time() - _sum_start:.1f}s)", flush=True)

else:
    # インデックス済み: ファイルパスだけで新規ファイルを検出（内容は読まない）
    # _indexed_ids の各キーは「絶対パス_part_N」形式なので、絶対パスで前方一致で照合する
    _data_file_ids = _scan_data_file_ids("data")
    _indexed_paths = {re.sub(r"_part_\d+$", "", k) for k in _indexed_ids}
    _new_ids = _data_file_ids - _indexed_paths

    if _new_ids:
        # 差分あり: 新規ファイルだけ読み込んでインデックス化
        print(f"新規ファイルを {len(_new_ids)} 件検出しました。差分インデックスを構築します。", flush=True)
        for fid in _new_ids:
            print(f"  追加: {os.path.basename(fid)}", flush=True)

        _load_start = _time.time()
        new_documents = merge_documents_by_file(
            SimpleDirectoryReader(input_files=list(_new_ids), filename_as_id=True).load_data()
        )
        print(f"  {len(new_documents)} 件読み込み完了 ({_time.time() - _load_start:.1f}s)", flush=True)

        _idx_start = _time.time()
        build_detail_indexes(new_documents, PERSIST_DIR)
        print(f"  詳細インデックス完了 ({_time.time() - _idx_start:.1f}s)", flush=True)

        storage_context = StorageContext.from_defaults(persist_dir=_summary_dir)
        summary_index = cast(VectorStoreIndex, load_index_from_storage(storage_context))

        new_nodes = []
        for doc in new_documents:
            print(f"  [サマリー生成] {os.path.basename(doc.doc_id)}", flush=True)
            summary = generate_summary(doc, SUMMARY_CACHE_PATH)
            new_nodes.append(IndexNode(text=summary, index_id=doc.doc_id))
        summary_index.insert_nodes(new_nodes)
        summary_index.storage_context.persist(persist_dir=_summary_dir)
        print("差分インデックスの構築が完了しました。", flush=True)

    else:
        # 差分なし: インデックスをロードするだけ（ファイル内容読み込みなし）
        print("保存済みインデックスをロード中...", flush=True)
        _load_idx_start = _time.time()
        storage_context = StorageContext.from_defaults(persist_dir=_summary_dir)
        summary_index = cast(VectorStoreIndex, load_index_from_storage(storage_context))
        print(f"インデックスのロード完了 ({_time.time() - _load_idx_start:.1f}s)", flush=True)

# 子層は LazyRetrieverDict で遅延ロード（起動時にディスクアクセスなし）
lazy_retriever_dict = LazyRetrieverDict(PERSIST_DIR)

# =========================================================================
# 11. RecursiveRetriever + RetrieverQueryEngine の構築
#
# RecursiveRetriever の動作:
#   - "vector" キーで vector_retriever（親層）を起点に検索開始
#   - IndexNode がヒットしたら lazy_retriever_dict からその doc_id の Retriever を取得
#   - 子層の Retriever が生チャンクテキストをそのまま SYNTHESIZE に渡す
# =========================================================================
# ① 複数ファイルにまたがる質問に対応するため similarity_top_k=2 に設定
vector_retriever = summary_index.as_retriever(similarity_top_k=2)

# lazy_retriever_dict に "vector" キーを追加して親層 retriever と統合する
lazy_retriever_dict["vector"] = vector_retriever

recursive_retriever = RecursiveRetriever(
    "vector",
    retriever_dict=lazy_retriever_dict,
    verbose=False,
)

# QA プロンプトテンプレート: 静的な指示文を先頭に、動的な部分（コンテキスト・質問）を末尾に配置。
# キャッシュは「先頭から一致した部分」のみ対象になるため、変わらない指示文を前に置く。
_QA_TEMPLATE = PromptTemplate(
    "以下のコンテキスト情報のみを根拠として、質問に答えてください。\n"
    "コンテキストに記載がない情報は「記載がありません」と答えてください。\n"
    "\n"
    "コンテキスト:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "\n"
    "質問: {query_str}\n"
    "回答:"
)

query_engine = RetrieverQueryEngine.from_args(
    recursive_retriever,
    text_qa_template=_QA_TEMPLATE,
    node_postprocessors=[OVReranker(top_n=3)],
    streaming=True,
)

# =========================================================================
# 12. クエリ実行（対話ループ）
# =========================================================================
import time

print("\n準備完了。質問を入力してください（終了: exit または Ctrl+C）")
while True:
    try:
        question = input("\n質問: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n終了します。")
        break
    if question.lower() == "exit":
        break
    if not question:
        continue  # 空入力は無視して次の質問へ

    # ICA が 400/500 を返した場合は指数バックオフでリトライ（最大5回）
    max_attempts = 5
    for attempt in range(max_attempts):
        try:
            print("検索中...", end="\r", flush=True)
            _t = time.time()
            response = query_engine.query(question)
            assert isinstance(response, StreamingResponse)
            print(f"{'':12}\r", end="", flush=True)  # 「検索中...」を消す
            print(f"\n回答（{time.time()-_t:.1f}s）: ", end="", flush=True)
            response.print_response_stream()
            print()  # 回答後の改行
            break
        except Exception as e:
            err = str(e)
            is_retryable = "400" in err or "500" in err
            if is_retryable and attempt < max_attempts - 1:
                wait = 60 * (2 ** attempt)  # 60 → 120 → 240 → 480 秒
                print(f"\nICAエラー検出（試行 {attempt + 1}/{max_attempts}）。{wait}秒待機してリトライ...")
                time.sleep(wait)
            else:
                print(f"\nエラーが発生しました: {e}")
                break
