"""API keys and the tenants they belong to.

`CITERAG_API_KEYS` holds `tenant:key` entries separated by commas or newlines. A key is
given in plain text or as `sha256:<hex>`, the digest of the key, so the configuration does
not have to contain the secret. Only digests are kept in memory, and lookups compare every
digest in constant time.
"""

import hashlib
import hmac
import re
from dataclasses import dataclass

DEFAULT_TENANT = "default"
# Tenant names become directory and collection names, so keep them short and plain.
TENANT_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
MIN_KEY_LENGTH = 16
HASH_PREFIX = "sha256:"
_HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


class APIKeyConfigError(ValueError):
    """`CITERAG_API_KEYS` is malformed."""


def validate_tenant(name: str) -> str:
    """Return `name` if it is a valid tenant name, else raise `ValueError`."""
    if not TENANT_PATTERN.fullmatch(name):
        raise ValueError(
            f"Invalid tenant name {name!r}: use 1-63 lowercase letters, digits, '-' or '_', "
            "starting with a letter or digit."
        )
    return name


def hash_key(key: str) -> str:
    """The `sha256:<hex>` form of `key`, accepted in `CITERAG_API_KEYS`."""
    return HASH_PREFIX + hashlib.sha256(key.encode()).hexdigest()


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode()).digest()


@dataclass(frozen=True)
class KeyRing:
    """The configured API keys, as SHA-256 digests mapped to tenants."""

    entries: tuple[tuple[bytes, str], ...] = ()

    @classmethod
    def parse(cls, spec: str) -> "KeyRing":
        """Parse a `CITERAG_API_KEYS` value. Errors never include the key itself."""
        entries: list[tuple[bytes, str]] = []
        owners: dict[bytes, str] = {}
        for position, raw in enumerate(re.split(r"[,\n]", spec), start=1):
            item = raw.strip()
            if not item:
                continue
            tenant, sep, key = item.partition(":")
            tenant, key = tenant.strip(), key.strip()
            where = f"CITERAG_API_KEYS entry {position}"
            if not sep or not key:
                raise APIKeyConfigError(
                    f"{where}: expected 'tenant:key' (entries are separated by commas or "
                    "newlines, so a plain-text key cannot contain a comma)."
                )
            try:
                validate_tenant(tenant)
            except ValueError as exc:
                raise APIKeyConfigError(f"{where}: {exc}") from None
            if key.startswith(HASH_PREFIX):
                hex_digest = key[len(HASH_PREFIX) :].lower()
                if not _HEX_DIGEST.fullmatch(hex_digest):
                    raise APIKeyConfigError(
                        f"{where}: a hashed key must be 'sha256:' and 64 hex digits."
                    )
                digest = bytes.fromhex(hex_digest)
            # The length of a hashed key cannot be checked; only plain keys are.
            elif len(key) < MIN_KEY_LENGTH:
                raise APIKeyConfigError(
                    f"{where}: keys must be at least {MIN_KEY_LENGTH} characters long."
                )
            else:
                digest = _digest(key)
            owner = owners.setdefault(digest, tenant)
            if owner != tenant:
                raise APIKeyConfigError(
                    f"{where}: the same key is configured for tenants {owner!r} and {tenant!r}."
                )
            entries.append((digest, tenant))
        return cls(tuple(entries))

    @property
    def enabled(self) -> bool:
        """Whether any key is configured; without keys the API is open."""
        return bool(self.entries)

    @property
    def tenants(self) -> frozenset[str]:
        return frozenset(tenant for _, tenant in self.entries)

    def tenant_for(self, key: str) -> str | None:
        """The tenant that owns `key`, or None if no configured key matches."""
        digest = _digest(key)
        found: str | None = None
        # Compare against every entry, without stopping early, so the time taken does not
        # depend on which entry matched.
        for candidate, tenant in self.entries:
            if hmac.compare_digest(candidate, digest):
                found = tenant
        return found
