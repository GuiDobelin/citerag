import copy
import hashlib
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import get_args

from citerag import loaders
from citerag.auth import DEFAULT_TENANT, validate_tenant
from citerag.bm25 import BM25Index
from citerag.chunking import split_text
from citerag.config import Settings
from citerag.embeddings import Embedder, FastEmbedEmbedder, HashEmbedder
from citerag.fetch import Fetcher
from citerag.fusion import DEFAULT_RRF_K, rrf_fuse
from citerag.llm import ClaudeGenerator, ExtractiveGenerator, Generator
from citerag.models import Answer, Chunk, DocumentInfo, Done, Hit, RetrievalMode, StreamEvent
from citerag.pricing import DEFAULT_PRICES
from citerag.rerank import FastEmbedReranker, Reranker, rerank
from citerag.store import MemoryStore, QdrantStore, VectorStore

logger = logging.getLogger(__name__)

RETRIEVAL_MODES: tuple[RetrievalMode, ...] = get_args(RetrievalMode)
# In hybrid mode each retriever returns this many times `k` candidates before fusion, so a
# chunk ranked just below `k` by both retrievers can still win.
CANDIDATE_FACTOR = 4

QueryObserver = Callable[[dict], None]
_query_observer: ContextVar[QueryObserver | None] = ContextVar(
    "citerag_query_observer", default=None
)


@contextmanager
def observe_queries(observer: QueryObserver) -> Iterator[None]:
    """Pass the fields of the `query` event of every question asked in this context to
    `observer` too, e.g. to count them as metrics. A question belongs to the context it was
    asked in, so a streamed answer reaches the observer even if it ends elsewhere."""
    token = _query_observer.set(observer)
    try:
        yield
    finally:
        _query_observer.reset(token)


def store_for(settings: Settings, tenant: str, dim: int) -> VectorStore:
    """The vector store that holds `tenant`'s documents.

    The default tenant uses `CITERAG_DATA_DIR` and `CITERAG_QDRANT_COLLECTION` themselves, so
    an index created before tenants existed stays where it is. Other tenants get
    `<data_dir>/tenants/<tenant>` and the collection `<collection>__<tenant>`.
    """
    validate_tenant(tenant)
    default = tenant == DEFAULT_TENANT
    if settings.store == "qdrant":
        collection = settings.qdrant_collection
        return QdrantStore(
            settings.qdrant_url or ":memory:",
            collection if default else f"{collection}__{tenant}",
            dim,
        )
    return MemoryStore(settings.data_dir if default else settings.data_dir / "tenants" / tenant)


class RAG:
    """Ingest documents, retrieve relevant chunks, and generate cited answers.

    Retrieval ranks chunks by vector similarity, by BM25 keyword relevance, or by both fused
    with Reciprocal Rank Fusion (`hybrid`). The keyword index lives in memory: it is built
    from the store on the first keyword or hybrid query and kept in sync by `ingest` and
    `delete`, so documents should be removed through `RAG.delete`, not on the store. When
    the store can be shared with other processes (it has a `generation()`, like Qdrant), the
    index is also rebuilt on the next keyword or hybrid query after any process changed it.

    An optional `reranker` then rescores the best `rerank_candidates` chunks by reading each
    one together with the question, and keeps the top `k` of its ranking.
    """

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        generator: Generator,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        top_k: int = 5,
        retrieval_mode: RetrievalMode = "hybrid",
        rrf_k: int = DEFAULT_RRF_K,
        reranker: Reranker | None = None,
        rerank_candidates: int = 20,
        fetcher: Fetcher | None = None,
        tenant: str = DEFAULT_TENANT,
    ) -> None:
        if retrieval_mode not in RETRIEVAL_MODES:
            raise ValueError(f"retrieval_mode must be one of {', '.join(RETRIEVAL_MODES)}.")
        if rrf_k < 0:
            raise ValueError("rrf_k must be >= 0.")
        if rerank_candidates < 1:
            raise ValueError("rerank_candidates must be >= 1.")
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.retrieval_mode = retrieval_mode
        self.rrf_k = rrf_k
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates
        self.fetcher = fetcher or Fetcher()
        # Whose index this is; only used to label the `query` log event.
        self.tenant = tenant
        # Guards the keyword index together with the store writes it mirrors.
        self._lock = threading.RLock()
        self._keyword_index: BM25Index | None = None
        # The store's `generation()` when the keyword index was built from it.
        self._keyword_generation: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings | None = None, tenant: str = DEFAULT_TENANT) -> "RAG":
        """Build a RAG over `tenant`'s index (see `store_for`) from `settings`."""
        s = settings or Settings()
        models = cls.models_from_settings(s)
        return models.with_store(store_for(s, tenant, models.embedder.dim), tenant)

    @classmethod
    def models_from_settings(cls, settings: Settings) -> "RAG":
        """The models and retrieval settings from `settings` over an empty, unsaved store.

        Point it at a real index with `with_store`. Kept apart from opening a store so that a
        store that fails to open (an unreachable Qdrant) does not cost a reload of the models.
        """
        s = settings
        embedder: Embedder = (
            HashEmbedder() if s.embedder == "hash" else FastEmbedEmbedder(s.embedding_model)
        )
        generator: Generator = (
            ExtractiveGenerator()
            if s.generator == "extractive"
            else ClaudeGenerator(
                s.claude_model,
                s.claude_effort,
                s.max_answer_tokens,
                prices={**DEFAULT_PRICES, **s.model_prices},
            )
        )
        reranker = FastEmbedReranker(s.rerank_model) if s.reranker == "fastembed" else None
        fetcher = Fetcher(
            max_bytes=s.max_upload_mb * 1024 * 1024,
            allow_private=s.allow_private_urls,
            timeout=s.url_timeout,
        )
        return cls(
            embedder,
            MemoryStore(),
            generator,
            s.chunk_size,
            s.chunk_overlap,
            s.top_k,
            retrieval_mode=s.retrieval_mode,
            rrf_k=s.rrf_k,
            reranker=reranker,
            rerank_candidates=s.rerank_candidates,
            fetcher=fetcher,
        )

    def with_store(self, store: VectorStore, tenant: str | None = None) -> "RAG":
        """A RAG with the same models and settings over another store, e.g. another tenant's
        (`tenant` names it in logs; by default it keeps this RAG's).

        The embedder, generator, reranker and fetcher are shared, not copied, so models are
        loaded once however many stores there are. The keyword index and its lock are the
        store's own.
        """
        rag = copy.copy(self)
        rag.store = store
        if tenant is not None:
            rag.tenant = tenant
        rag._lock = threading.RLock()
        rag._keyword_index = None
        rag._keyword_generation = None
        return rag

    def ingest(self, filename: str, data: bytes) -> DocumentInfo:
        """Index a file. Re-ingesting identical content replaces the previous copy."""
        return self._ingest(filename, filename, data)

    def ingest_url(self, url: str) -> DocumentInfo:
        """Download and index a web page or document. The final URL becomes its `source`.

        Raises `citerag.fetch.URLFetchError` (or its subclasses `BlockedURLError` and
        `ResponseTooLargeError`) when the URL can't be fetched, and the same errors as `ingest`
        for content that can't be indexed.
        """
        fetched = self.fetcher.fetch(url)
        return self._ingest(fetched.url, fetched.filename, fetched.data)

    def _ingest(self, source: str, filename: str, data: bytes) -> DocumentInfo:
        doc_id = hashlib.sha256(data).hexdigest()[:16]
        chunks = [
            Chunk(id=f"{doc_id}:{n}", doc_id=doc_id, source=source, page=page, text=text)
            for n, (page, text) in enumerate(
                (page, piece)
                for page, page_text in loaders.load(filename, data)
                for piece in split_text(page_text, self.chunk_size, self.chunk_overlap)
            )
        ]
        if not chunks:
            raise ValueError(f"No extractable text found in '{source}'.")
        vectors = self.embedder.embed([c.text for c in chunks])
        with self._lock, self._resync_on_error():
            self.store.delete(doc_id)
            self.store.add(chunks, vectors)
            if self._keyword_index is not None:
                self._keyword_index.delete(doc_id)
                self._keyword_index.add(chunks)
        return DocumentInfo(doc_id=doc_id, source=source, chunks=len(chunks))

    def documents(self) -> list[DocumentInfo]:
        return self.store.documents()

    def delete(self, doc_id: str) -> bool:
        """Remove a document from the store and the keyword index. False if it was unknown."""
        with self._lock, self._resync_on_error():
            deleted = self.store.delete(doc_id)
            if self._keyword_index is not None:
                self._keyword_index.delete(doc_id)
            return deleted

    def retrieve(
        self,
        question: str,
        k: int | None = None,
        doc_ids: list[str] | None = None,
        mode: RetrievalMode | None = None,
    ) -> list[Hit]:
        k = self.top_k if k is None else k
        if k < 1:
            raise ValueError("k must be >= 1.")
        selected_mode = self.retrieval_mode if mode is None else mode
        if selected_mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {', '.join(RETRIEVAL_MODES)}.")
        if self.reranker is None:
            return self._first_stage(question, k, doc_ids, selected_mode)
        # The reranker always sees at least `k` candidates, so it can fill the requested `k`.
        candidates = self._first_stage(
            question, max(k, self.rerank_candidates), doc_ids, selected_mode
        )
        return rerank(self.reranker, question, candidates, k)

    def _first_stage(
        self, question: str, k: int, doc_ids: list[str] | None, mode: RetrievalMode
    ) -> list[Hit]:
        if mode == "keyword":
            return self._keywords().search(question, k, doc_ids)
        vector = self.embedder.embed([question])[0]
        if mode == "vector":
            return self.store.search(vector, k, doc_ids)
        pool = k * CANDIDATE_FACTOR
        rankings = [
            self.store.search(vector, pool, doc_ids),
            self._keywords().search(question, pool, doc_ids),
        ]
        return rrf_fuse(rankings, k=self.rrf_k, limit=k)

    def ask(
        self,
        question: str,
        k: int | None = None,
        doc_ids: list[str] | None = None,
        mode: RetrievalMode | None = None,
    ) -> Answer:
        log = QueryLog(self, k, doc_ids, mode)
        try:
            hits = self.retrieve(question, k, doc_ids, mode)
            log.retrieved(hits)
            answer = self.generator.generate(question, hits)
        except Exception as exc:
            log.finish(error=exc)
            raise
        log.finish(answer)
        return answer

    def ask_stream(
        self,
        question: str,
        k: int | None = None,
        doc_ids: list[str] | None = None,
        mode: RetrievalMode | None = None,
    ) -> Iterator[StreamEvent]:
        """Like `ask`, but yields the answer as it is generated. The last event is `Done`.

        Retrieval runs before this returns, so its errors surface here rather than mid-stream.
        The `query` log event is emitted when the stream ends, fails or is closed early, so
        close it (or exhaust it) when the client goes away.
        """
        log = QueryLog(self, k, doc_ids, mode)
        try:
            hits = self.retrieve(question, k, doc_ids, mode)
        except Exception as exc:
            log.finish(error=exc)
            raise
        log.retrieved(hits)
        return _logged_stream(self.generator.stream(question, hits), log)

    def _keywords(self) -> BM25Index:
        """The keyword index, built from every chunk in the store the first time it is needed
        and rebuilt whenever a shared store reports a new generation."""
        # Read before the chunks, so a write that lands while they are read moves the
        # generation again and the next query rebuilds instead of keeping a partial view; and
        # outside the lock, so concurrent queries don't queue behind a store round trip.
        try:
            generation = self._store_generation()
        except Exception:
            if self._keyword_index is None:
                raise
            # Keyword search works from memory; serve the last index rather than fail.
            logger.warning("Could not check the store for changes; using the last keyword index")
            return self._keyword_index
        with self._lock:
            if self._keyword_index is None or generation != self._keyword_generation:
                index = BM25Index()
                index.add(self.store.chunks())
                self._keyword_index = index
                self._keyword_generation = generation
            return self._keyword_index

    def _store_generation(self) -> str | None:
        generation = getattr(self.store, "generation", None)
        return generation() if callable(generation) else None

    @contextmanager
    def _resync_on_error(self) -> Iterator[None]:
        """If a store write fails midway, drop the keyword index so it is rebuilt from the store
        on the next query instead of drifting from it."""
        try:
            yield
        except BaseException:
            self._keyword_index = None
            raise


class QueryLog:
    """Times one question and logs it once as a `query` event (at INFO, or WARNING when it
    failed) with the tenant, retrieval settings, latencies, model, tokens and cost.

    The question, the passages and the answer are never logged: they are the users' data.
    """

    def __init__(
        self,
        rag: RAG,
        k: int | None,
        doc_ids: list[str] | None,
        mode: RetrievalMode | None,
    ) -> None:
        self.started = time.perf_counter()
        self.fields: dict = {
            "event": "query",
            "tenant": rag.tenant,
            "mode": rag.retrieval_mode if mode is None else mode,
            "k": rag.top_k if k is None else k,
            "doc_filter": None if doc_ids is None else len(doc_ids),
            "reranked": rag.reranker is not None,
            "hits": None,
            "retrieval_ms": None,
        }
        self.model = getattr(rag.generator, "name", None)
        self.observer = _query_observer.get()
        self.done = False

    def retrieved(self, hits: list[Hit]) -> None:
        self.fields["hits"] = len(hits)
        self.fields["retrieval_ms"] = self._elapsed_ms()

    def finish(
        self,
        answer: Answer | None = None,
        error: BaseException | None = None,
        cancelled: bool = False,
    ) -> None:
        """Log the event; later calls do nothing."""
        if self.done:
            return
        self.done = True
        outcome = "error" if error else "cancelled" if cancelled else "ok"
        usage = answer.usage if answer else None
        fields = {
            **self.fields,
            "total_ms": self._elapsed_ms(),
            "outcome": outcome,
            # The exception type only: messages can quote the request.
            "error": type(error).__name__ if error else None,
            "model": answer.model if answer else self.model,
            "citations": len(answer.citations) if answer else None,
            "input_tokens": usage.input_tokens if usage else None,
            "output_tokens": usage.output_tokens if usage else None,
            "cache_creation_input_tokens": usage.cache_creation_input_tokens if usage else None,
            "cache_read_input_tokens": usage.cache_read_input_tokens if usage else None,
            "cost_usd": usage.cost_usd if usage else None,
        }
        level = logging.WARNING if error else logging.INFO
        logger.log(level, "query %s", outcome, extra=fields)
        if self.observer is not None:
            try:
                self.observer(fields)
            except Exception:
                # Metrics are best effort: never fail or lose the answer because of them.
                logger.exception("Query observer failed")

    def _elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.started) * 1000, 1)


def _logged_stream(events: Iterator[StreamEvent], log: QueryLog) -> Iterator[StreamEvent]:
    """Pass `events` through and log the question once the stream is over: after `Done`,
    on an error, or when the consumer closes it early. Closing it also closes `events`, so an
    abandoned answer stops the model call instead of leaving it running."""
    answer: Answer | None = None
    exhausted = False
    try:
        for event in events:
            if isinstance(event, Done):
                answer = event.answer
            yield event
        exhausted = True
    except Exception as exc:
        log.finish(error=exc)
        raise
    finally:
        close = getattr(events, "close", None)
        if callable(close):
            close()
        if answer is not None:
            log.finish(answer)
        elif exhausted:
            log.finish(error=RuntimeError("The answer stream ended without a Done event."))
        else:
            log.finish(cancelled=True)
