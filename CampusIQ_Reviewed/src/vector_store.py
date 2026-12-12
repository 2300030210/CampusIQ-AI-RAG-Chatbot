"""FAISS vector index persistence."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np


def build_index(vectors: np.ndarray):
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_index(index: Any, vectors: np.ndarray, metadata: list[dict[str, Any]],
               fingerprint: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(directory / "campusiq.faiss"))
    np.save(directory / "embeddings.npy", vectors)
    (directory / "metadata.json").write_text(
        json.dumps({"fingerprint": fingerprint, "documents": metadata}, ensure_ascii=False),
        encoding="utf-8",
    )


def load_index(directory: Path) -> tuple[Any, np.ndarray, dict[str, Any]]:
    index = faiss.read_index(str(directory / "campusiq.faiss"))
    vectors = np.load(directory / "embeddings.npy")
    payload = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    return index, vectors, payload
