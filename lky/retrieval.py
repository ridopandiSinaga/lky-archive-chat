"""Passage retrieval for both the chat application and the evaluation runner."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "archive.json"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
MODEL_CACHE = Path.home() / ".cache" / "lky-archive" / "fastembed"
# Minimum cosine similarity for including a passage in the answer context.
MIN_COSINE = 0.45
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_STOP_WORDS = set("""
    a an and are as at be been being by can could did do does during for from had has
    have he her here him his how i if in into is it its kuan lee like me most my of on
    or our say said says she should so some than that the their them then there these
    they think this those to us was we were what when where which who whom why will
    with would yew you your about tell explain according viewed view views considered
    stance quote quotes exact exactly please describe discuss archive documented recorded
""".split())


@lru_cache(maxsize=1)
def _embedding_model():
    from fastembed import TextEmbedding

    return TextEmbedding(EMBEDDING_MODEL, cache_dir=str(MODEL_CACHE), threads=2)


class Archive:
    """Search archive passages by cosine similarity to a BGE query embedding."""

    def __init__(self, path=None):
        docs = json.loads(Path(path or DATA_PATH).read_text(encoding="utf-8-sig"))
        passages = {}
        for doc in docs:
            for passage in doc["passages"]:
                pid = passage["id"]
                if pid in passages:
                    raise ValueError(f"Duplicate passage ID: {pid}")
                passages[pid] = {
                    "id": pid,
                    "doc_id": doc["id"],
                    "title": doc["title"],
                    "date": doc["date"],
                    "kind": doc["kind"],
                    "url": passage.get("url") or doc["url"],
                    "locator": passage["locator"],
                    "text": passage["text"],
                }

        self._passages = list(passages.values())
        if not self._passages:
            return

        self._encoder = _embedding_model()
        texts = [f"{passage['title']}. {passage['text']}" for passage in self._passages]
        embeddings = np.stack(list(self._encoder.passage_embed(texts))).astype(np.float32)
        # Normalize each passage once so a dot product gives its cosine similarity.
        lengths = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self._vectors = embeddings / np.maximum(lengths, 1e-12)

    def search(self, query, *, k=5):
        """Rank archive passages for one prepared search query."""
        query = query.strip()
        if k < 1 or not self._passages or not query:
            return []

        # BGE receives the full query if it contains a searchable word.
        words = _WORDS.findall(query.casefold())[:128]
        if not any(len(word) > 1 and word not in _STOP_WORDS for word in words):
            return []

        # FastEmbed returns a sequence of vectors even for one question.
        vectors = self._encoder.query_embed(query)
        query_vector = np.asarray(next(iter(vectors)), dtype=np.float32)
        length = float(np.linalg.norm(query_vector))
        unit_query = query_vector / max(length, 1e-12)
        scores = self._vectors @ unit_query

        top_indices = np.argsort(-scores, kind="stable")[:k]
        return [
            self._passages[index].copy()
            for index in top_indices
            if scores[index] >= MIN_COSINE
        ]
