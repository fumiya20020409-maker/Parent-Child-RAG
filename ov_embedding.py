"""
軽量 OpenVINO Embedding — optimum.intel / torch / transformers 不要。
依存: openvino, tokenizers, numpy
import 時間: ~1秒 (vs OpenVINOEmbedding の ~70秒)
"""
from __future__ import annotations
import os
from typing import Any, List, Optional

import numpy as np
from tokenizers import Tokenizer
import openvino as ov

from llama_index.core.base.embeddings.base import (
    DEFAULT_EMBED_BATCH_SIZE,
    BaseEmbedding,
    Embedding,
)
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.callbacks import CallbackManager


class FastOVEmbedding(BaseEmbedding):
    """
    openvino + tokenizers(Rust) だけで動く軽量 Embedding。
    paraphrase_ov/ のような変換済みモデルフォルダを指定して使う。
    """

    model_id_or_path: str = Field(description="変換済み OV モデルフォルダのパス")
    device: str = Field(default="GPU", description="OV デバイス (CPU / GPU)")
    max_length: int = Field(default=512, description="最大トークン数")
    ov_cache_dir: Optional[str] = Field(default=None, description="GPU カーネルキャッシュ先")

    _tokenizer: Any = PrivateAttr()
    _compiled: Any = PrivateAttr()

    def __init__(
        self,
        model_id_or_path: str,
        device: str = "GPU",
        max_length: int = 512,
        ov_cache_dir: Optional[str] = None,
        embed_batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        callback_manager: Optional[CallbackManager] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_id_or_path=model_id_or_path,
            device=device,
            max_length=max_length,
            ov_cache_dir=ov_cache_dir,
            embed_batch_size=embed_batch_size,
            callback_manager=callback_manager,
            **kwargs,
        )
        # tokenizer.json (Rust バイナリ) を直接ロード — transformers 不要
        tok_path = os.path.join(model_id_or_path, "tokenizer.json")
        tokenizer = Tokenizer.from_file(tok_path)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=max_length)
        tokenizer.enable_truncation(max_length=max_length)
        self._tokenizer = tokenizer

        # OV モデルをコンパイル
        core = ov.Core()
        ov_config: dict = {}
        if ov_cache_dir:
            ov_config["CACHE_DIR"] = ov_cache_dir
        model = core.read_model(os.path.join(model_id_or_path, "openvino_model.xml"))
        self._compiled = core.compile_model(model, device, ov_config)

    @classmethod
    def class_name(cls) -> str:
        return "FastOVEmbedding"

    def _encode(self, texts: List[str]) -> List[Embedding]:
        enc = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in enc], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        token_type_ids = np.zeros_like(input_ids, dtype=np.int64)

        result = self._compiled({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        })
        last_hidden = result[0]  # (batch, seq, 384)

        # mean pooling（attention_mask でパディング部分を除外）
        mask = attention_mask[:, :, np.newaxis].astype(np.float32)
        pooled = (last_hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1e-9)

        # L2 正規化
        norm = np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-9)
        pooled = pooled / norm
        return pooled.tolist()

    def _get_query_embedding(self, query: str) -> Embedding:
        return self._encode([query])[0]

    def _get_text_embedding(self, text: str) -> Embedding:
        return self._encode([text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[Embedding]:
        return self._encode(texts)

    async def _aget_query_embedding(self, query: str) -> Embedding:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> Embedding:
        return self._get_text_embedding(text)
