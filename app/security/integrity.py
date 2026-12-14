"""
SHA-256 integrity layer.

Every event gets a deterministic hash of its canonical JSON before it
leaves the process. This lets any downstream consumer (S3 lifecycle
job, audit log, another service) verify the payload wasn't altered in
transit, and gives you tamper-evidence for free.
"""
import hashlib
import json
from typing import Any


def canonical_json(payload: dict[str, Any]) -> str:
    # sort_keys + fixed separators => same dict always hashes the same way
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def sha256_of(payload: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def verify(payload: dict[str, Any], expected_hash: str) -> bool:
    return sha256_of(payload) == expected_hash
