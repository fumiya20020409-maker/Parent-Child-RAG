"""
軽量 OpenVINO Reranker — torch / transformers / sentence_transformers 不要。
依存: openvino, tokenizers, numpy
import 時間: ~1秒 (vs sentence_transformers の CrossEncoder ~数十秒)

対応モデル: XLM-RoBERTa ベースの Cross-Encoder（BAAI/bge-reranker-base など）
           SequenceClassification (num_labels=1) のモデルを前提とする。
"""
from __future__ import annotations
import os
from typing import Any, Optional

import numpy as np
from tokenizers import Tokenizer
import openvino as ov


class FastOVReranker:
    """
    openvino + tokenizers(Rust) だけで動く軽量 Cross-Encoder Reranker。
    ov_bge_reranker/ のような変換済みモデルフォルダを指定して使う。

    使用例:
        reranker = FastOVReranker("ov_bge_reranker", device="GPU")
        scores = reranker.predict([("質問", "チャンクA"), ("質問", "チャンクB")])
        # -> [0.85, 0.12] のような float のリスト
    """

    def __init__(
        self,
        model_id_or_path: str,
        device: str = "GPU",
        max_length: int = 256,
        ov_cache_dir: Optional[str] = None,
    ) -> None:
        # tokenizer.json (Rust バイナリ) を直接ロード — transformers 不要
        tok_path = os.path.join(model_id_or_path, "tokenizer.json")
        tokenizer = Tokenizer.from_file(tok_path)
        # XLM-RoBERTa の pad_token_id は 1
        tokenizer.enable_padding(pad_id=1, pad_token="<pad>", length=max_length)
        tokenizer.enable_truncation(max_length=max_length)
        self._tokenizer = tokenizer
        self._max_length = max_length

        # OV モデルをコンパイル
        core = ov.Core()
        ov_config: dict[str, Any] = {}
        if ov_cache_dir:
            ov_config["CACHE_DIR"] = ov_cache_dir
        model = core.read_model(os.path.join(model_id_or_path, "openvino_model.xml"))
        self._compiled = core.compile_model(model, device, ov_config)

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        """
        (query, text) ペアのリストを受け取り、関連度スコア（float）のリストを返す。
        bge-reranker-base は sigmoid(logit) で [0, 1] に正規化される。
        """
        if not pairs:
            return []

        texts = [f"{q} [SEP] {t}" for q, t in pairs]
        enc = self._tokenizer.encode_batch(texts)

        input_ids = np.array([e.ids for e in enc], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in enc], dtype=np.int64)

        # XLM-RoBERTa ベースのモデルは token_type_ids を持たない
        result = self._compiled({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        })

        # logits shape: (batch, 1) — sigmoid で確率化
        logits = result[0].squeeze(-1)          # (batch,)
        scores = 1.0 / (1.0 + np.exp(-logits))  # sigmoid
        return scores.tolist()
