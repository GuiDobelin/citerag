"""Vector stores: an in-process store for single-node use and Qdrant for scaling out."""

import json
import logging
import threading
import uuid
from collections import Counter
from pathlib import Path
from typing import Protocol

import numpy as np

from citerag.models import Chunk, DocumentInfo, Hit

logger = logging.getLogger(__name__)

# Collection metadata key that QdrantStore changes on every write (see `QdrantStore.generation`).
GENERATION_KEY = "citerag_generation"

# MemoryStore and the reranker rank on scores rounded to this many decimals, so float32 noise
# that differs between BLAS/CPU builds (e.g. 1.8e-09 vs 0.0 for the same dot product) does not
# reorder hits, except in the rare case of two values straddling a rounding boundary.
RANK_DECIMALS = 6


class VectorStore(Protocol):
    """What RAG needs from a store.

    A store that other processes can write to may also define `generation() -> str | None`,
    a token that changes whenever any process changes the stored chunks. RAG compares it
    before each keyword search and rebuilds its in-memory keyword index when it moved.
    """

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, vector: np.ndarray, k: int, doc_ids: list[str] | None = None) -> list[Hit]: ...
    def documents(self) -> list[DocumentInfo]: ...
    def chunks(self) -> list[Chunk]: ...
    def delete(self, doc_id: str) -> bool: ...


class MemoryStore:
    """Brute-force cosine search in NumPy, optionally persisted to `path`.

    Fast up to a few hundred thousand chunks; beyond that, switch to QdrantStore.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._chunks: list[Chunk] = []
        self._vectors: np.ndarray | None = None
        if path and (path / "chunks.json").exists():
            self._chunks = [Chunk(**c) for c in json.loads((path / "chunks.json").read_text())]
            # Deleting the last document leaves an empty chunks.json and no vectors.npy.
            if self._chunks:
                self._vectors = np.load(path / "vectors.npy")

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        with self._lock:
            self._chunks.extend(chunks)
            self._vectors = (
                vectors if self._vectors is None else np.vstack([self._vectors, vectors])
            )
            self._save()

    def search(self, vector: np.ndarray, k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        with self._lock:
            if self._vectors is None or not self._chunks:
                return []
            scores = self._vectors @ vector
            if doc_ids:
                allowed = np.array([c.doc_id in doc_ids for c in self._chunks])
                scores = np.where(allowed, scores, -np.inf)
            top = _top_k(scores, k)
            return [
                Hit(chunk=self._chunks[i], score=float(scores[i]))
                for i in top
                if np.isfinite(scores[i])
            ]

    def documents(self) -> list[DocumentInfo]:
        with self._lock:
            counts = Counter(c.doc_id for c in self._chunks)
            sources = {c.doc_id: c.source for c in self._chunks}
            return [DocumentInfo(doc_id=d, source=sources[d], chunks=n) for d, n in counts.items()]

    def chunks(self) -> list[Chunk]:
        """Every stored chunk, e.g. to rebuild the keyword index at start-up."""
        with self._lock:
            return list(self._chunks)

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            keep = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
            if len(keep) == len(self._chunks):
                return False
            self._chunks = [self._chunks[i] for i in keep]
            self._vectors = self._vectors[keep] if keep else None
            self._save()
            return True

    def _save(self) -> None:
        if not self._path:
            return
        self._path.mkdir(parents=True, exist_ok=True)
        (self._path / "chunks.json").write_text(
            json.dumps([c.model_dump() for c in self._chunks], ensure_ascii=False)
        )
        if self._vectors is not None:
            np.save(self._path / "vectors.npy", self._vectors)
        else:
            (self._path / "vectors.npy").unlink(missing_ok=True)


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the `k` best scores, best first, in the same order on every platform.

    A plain `np.argsort` is unstable and NumPy picks a SIMD sort per CPU, so equal scores
    came back in a platform-dependent order (#116). Scores are compared after rounding to
    `RANK_DECIMALS` and ties go to the chunk added first, including at the k-th place, so
    scores closer than that may come back slightly out of order. NaN ranks last.
    """
    if k <= 0:
        return np.empty(0, dtype=np.intp)
    key = np.round(scores, RANK_DECIMALS)
    # np.partition treats NaN as the largest value; rank it with the filtered-out chunks.
    key[np.isnan(key)] = -np.inf
    if k < len(key):
        # Keep every index tied with the k-th best, then sort that short list stably.
        threshold = np.partition(key, len(key) - k)[len(key) - k]
        candidates = np.flatnonzero(key >= threshold)
    else:
        candidates = np.arange(len(key))
    return candidates[np.argsort(-key[candidates], kind="stable")][:k]


class QdrantStore:
    """Qdrant-backed store. Pass url=":memory:" for an embedded instance (handy in tests).

    Several processes (API replicas, the CLI) can share one collection. Every write stores a
    new random token in the collection's metadata, which `generation` reads back so that
    in-memory indexes built from `chunks()` can tell when another process changed them.
    """

    def __init__(self, url: str, collection: str, dim: int) -> None:
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:
            raise ImportError(
                "qdrant-client is not installed. Run `pip install citerag[qdrant]`."
            ) from exc
        self._models = models
        self._client = QdrantClient(location=url) if url == ":memory:" else QdrantClient(url=url)
        self._collection = collection
        if not self._client.collection_exists(collection):
            self._client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )
            if url != ":memory:":  # embedded Qdrant ignores payload indexes
                self._client.create_payload_index(
                    collection, "doc_id", models.PayloadSchemaType.KEYWORD
                )

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        points = [
            self._models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.id)),
                vector=v.tolist(),
                payload=c.model_dump(),
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(self._collection, points=points)
        self._bump_generation()

    def search(self, vector: np.ndarray, k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        m = self._models
        query_filter = (
            m.Filter(must=[m.FieldCondition(key="doc_id", match=m.MatchAny(any=doc_ids))])
            if doc_ids
            else None
        )
        result = self._client.query_points(
            self._collection, query=vector.tolist(), limit=k, query_filter=query_filter
        )
        return [Hit(chunk=Chunk(**p.payload), score=p.score) for p in result.points]

    def documents(self) -> list[DocumentInfo]:
        counts: Counter[str] = Counter()
        sources: dict[str, str] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection, limit=1000, offset=offset, with_payload=["doc_id", "source"]
            )
            for p in points:
                counts[p.payload["doc_id"]] += 1
                sources[p.payload["doc_id"]] = p.payload["source"]
            if offset is None:
                break
        return [DocumentInfo(doc_id=d, source=sources[d], chunks=n) for d, n in counts.items()]

    def chunks(self) -> list[Chunk]:
        """Every stored chunk, e.g. to rebuild the keyword index at start-up."""
        out: list[Chunk] = []
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection, limit=1000, offset=offset, with_payload=True
            )
            out.extend(Chunk(**p.payload) for p in points)
            if offset is None:
                return out

    def delete(self, doc_id: str) -> bool:
        m = self._models
        doc_filter = m.Filter(
            must=[m.FieldCondition(key="doc_id", match=m.MatchValue(value=doc_id))]
        )
        if not self._client.count(self._collection, count_filter=doc_filter).count:
            return False
        self._client.delete(self._collection, points_selector=m.FilterSelector(filter=doc_filter))
        self._bump_generation()
        return True

    def generation(self) -> str | None:
        """The token written by the last change to this collection, or None if none was.

        None also means the server keeps no collection metadata (Qdrant before 1.16).
        """
        metadata = self._client.get_collection(self._collection).config.metadata or {}
        return metadata.get(GENERATION_KEY)

    def _bump_generation(self) -> None:
        # The points are already written, so a failure here must not fail the write: other
        # processes just won't notice it until the next one.
        try:
            self._client.update_collection(
                self._collection, metadata={GENERATION_KEY: uuid.uuid4().hex}
            )
        except Exception as exc:
            logger.warning(
                "Could not update the metadata of Qdrant collection %r (%s). Other processes "
                "sharing it may serve stale keyword results until the next write. Collection "
                "metadata needs Qdrant 1.16 or newer.",
                self._collection,
                exc,
            )
