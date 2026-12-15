"""One isolated index per tenant, behind a single set of models."""

import threading
from collections.abc import Callable

from citerag.auth import DEFAULT_TENANT, validate_tenant
from citerag.config import Settings
from citerag.pipeline import RAG, store_for


class RAGRegistry:
    """Creates one `RAG` per tenant on first use and keeps it for the life of the process.

    `build(tenant)` makes a tenant's RAG. Builds are serialised, so concurrent first requests
    for a tenant get the same instance, while lookups of tenants that already exist take no
    lock. Tenants come from the API keys, so the registry stays as small as that list.
    """

    def __init__(self, build: Callable[[str], RAG]) -> None:
        self._build = build
        self._rags: dict[str, RAG] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "RAGRegistry":
        """A registry whose tenants share the embedder, generator, reranker and fetcher built
        from `settings` the first time any tenant is used; only the store differs. The models
        are kept even if that tenant's store fails to open, so a retry does not reload them."""
        s = settings or Settings()
        models: RAG | None = None

        def build(tenant: str) -> RAG:
            # Called under the registry's lock, so the models are loaded once.
            nonlocal models
            if models is None:
                models = RAG.models_from_settings(s)
            return models.with_store(store_for(s, tenant, models.embedder.dim), tenant)

        return cls(build)

    def get(self, tenant: str = DEFAULT_TENANT) -> RAG:
        """The RAG over `tenant`'s index. Raises `ValueError` for an invalid tenant name."""
        rag = self._rags.get(tenant)
        if rag is not None:
            return rag
        validate_tenant(tenant)
        with self._lock:
            rag = self._rags.get(tenant)
            if rag is None:
                rag = self._rags[tenant] = self._build(tenant)
            return rag

    def tenants(self) -> list[str]:
        """The tenants whose RAG has been created so far."""
        with self._lock:
            return sorted(self._rags)
