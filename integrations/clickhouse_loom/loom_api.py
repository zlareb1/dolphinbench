"""HTTP client for the ClickHouse Loom memory API.

Memory and namespace calls are POST /v1/<op>. A namespace scoped token is
minted with POST /v1/admin/token.mint. GET /v1/whoami reads the verified
claims. Every persona call sends Authorization: Bearer <token> when a token
exists, and X-Loom-Code-Scope: <org>/<namespace>.
"""

from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


CODE_SCOPE_HEADER = "X-Loom-Code-Scope"

WRITER_OPS = frozenset({
    "memory.append_batch",
    "memory.bulk_set",
    "memory.delete",
    "memory.lock",
    "memory.move",
    "memory.outcome",
    "memory.outcome_run",
    "memory.pin",
    "memory.set",
    "memory.set_from_messages",
    "memory.update",
    "memory.update_by_id",
})


class LoomError(RuntimeError):
    """The Loom call could not be completed."""


class LoomReadOnlyError(LoomError):
    """A viewer binding refused a write."""


class LoomHttpError(LoomError):
    def __init__(self, status: int, path: str, detail: str):
        super().__init__(f"Loom HTTP {status} for {path}: {detail}")
        self.status = status
        self.path = path


class UrllibTransport:
    """Blocking HTTP transport. Tests inject their own transport instead."""

    def __init__(self, timeout: float = 60):
        self.timeout = timeout

    def request(self, method: str, url: str, *, headers: dict, body: dict | None):
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        request = Request(url, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise LoomHttpError(exc.code, url, detail) from exc
        except URLError as exc:
            raise LoomError(f"Loom request failed for {url}: {exc.reason}") from exc
        if not raw:
            return {}
        parsed = json.loads(raw.decode())
        if not isinstance(parsed, dict):
            raise LoomError(f"Loom response for {url} was not a JSON object")
        return parsed


class LoomClient:
    def __init__(self, base_url: str, org: str, transport):
        self.base_url = base_url.rstrip("/")
        self.org = org
        self.transport = transport

    def scope(self, namespace: str) -> str:
        return f"{self.org}/{namespace}"

    def headers(self, token: str, namespace: str) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            CODE_SCOPE_HEADER: self.scope(namespace),
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def request(self, method: str, path: str, *, token: str, namespace: str, body: dict | None):
        return self.transport.request(
            method,
            self.base_url + path,
            headers=self.headers(token, namespace),
            body=body,
        )

    def op(self, name: str, body: dict, *, token: str, namespace: str):
        return self.request("POST", f"/v1/{name}", token=token, namespace=namespace, body=body)

    def whoami(self, *, token: str, namespace: str):
        return self.request("GET", "/v1/whoami", token=token, namespace=namespace, body=None)

    def register_namespace(self, body: dict, *, token: str, namespace: str):
        return self.op("namespace.register", body, token=token, namespace=namespace)

    def mint_token(self, body: dict, *, token: str, namespace: str):
        return self.request(
            "POST", "/v1/admin/token.mint", token=token, namespace=namespace, body=body,
        )
