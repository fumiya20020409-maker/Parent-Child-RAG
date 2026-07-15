"""
OpenVINO モデル変換スクリプト（初回のみ実行）
  python convert_model.py
"""
import os
import shutil
from pathlib import Path

# オフラインモードを完全に無効化
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ.pop("TRANSFORMERS_OFFLINE", None)

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OV_MODEL_DIR = "./paraphrase_ov"
HF_CACHE_DIR = os.path.join(
    os.path.expanduser("~"),
    ".cache", "huggingface", "hub",
    "models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2"
)

# 壊れたキャッシュを削除（.incomplete ファイルが残っている場合）
if os.path.exists(HF_CACHE_DIR):
    incomplete = list(Path(HF_CACHE_DIR).rglob("*.incomplete"))
    if incomplete:
        print(f"壊れたキャッシュを削除します: {HF_CACHE_DIR}")
        shutil.rmtree(HF_CACHE_DIR)
        print("削除完了")

from llama_index.embeddings.huggingface_openvino import OpenVINOEmbedding

if os.path.exists(OV_MODEL_DIR):
    print(f"既に変換済みです: {OV_MODEL_DIR}")
else:
    print(f"モデルをダウンロードして OpenVINO 形式に変換します...")
    print(f"  モデル: {MODEL_NAME}")
    print(f"  保存先: {OV_MODEL_DIR}")
    OpenVINOEmbedding.create_and_save_openvino_model(MODEL_NAME, OV_MODEL_DIR)
    print(f"変換完了: {OV_MODEL_DIR}")
