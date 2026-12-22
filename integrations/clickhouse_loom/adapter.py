"""DolphinBench participant adapter for self-hosted ClickHouse Loom.

Each persona gets an empty namespace registered with kind memory. Ingestion
uses a namespace scoped writer token whose saves_to claim is that namespace.
freeze waits until listing is stable, then switches the evaluation client to
a viewer token. Self-hosted Loom memory processing is recorded at 0 USD.
Model cost comes from API reported usage and the local pricing snapshot.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import time
from pathlib import Path

from harness.adapter import InteractionRecord
from harness.costing import compute_call_cost, load_pricing
from harness.submission import check_total_cost, token_counts
from integrations.clickhouse_loom.loom_api import (
    CODE_SCOPE_HEADER,
    WRITER_OPS,
    LoomClient,
    LoomError,
    LoomReadOnlyError,
    UrllibTransport,
)

PERSONAS = ("morgan", "alex", "riley")
MODEL = "gpt-5.6-luna"
PROVIDER = "openai-compatible"
MEMORY_COST_USD = 0.0

ALLOWED_OPTIONS = frozenset({
    "agent_name",
    "api_key_env",
    "auth",
    "base_url",
    "base_url_env",
    "deployment",
    "index_poll_seconds",
    "index_timeout_seconds",
    "loom_api_key_env",
    "loom_org_env",
    "loom_owner_email_env",
    "loom_url",
    "loom_url_env",
    "max_turns",
    "memory_cost_usd",
    "model",
    "namespace_kind",
    "namespace_prefix",
    "org",
    "owner_email",
    "provider",
    "reasoning_effort",
    "ttl_seconds",
})

SYSTEM_PROMPT = (
    "You are the DolphinBench assistant for one persona. "
    "Save durable facts with loom_memory_set during ingestion. "
    "During tests, only read memory. Do not write, update, or delete memory. "
    "Use the simulated app tools to carry out the request. "
    "The user message starts with its narrative time."
)

LOOM_TOOLS = {
    "loom_memory_set": {
        "op": "memory.set",
        "phase": "ingestion",
        "description": "Save one durable fact in this persona's Loom namespace.",
        "parameters": {
            "type": "object",
            "properties": {
                "memory_key": {"type": "string"},
                "value": {"type": "string"},
                "memory_type": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["memory_key", "value"],
        },
    },
    "loom_memory_get": {
        "op": "memory.get",
        "phase": "any",
        "description": "Read one fact by memory_key from this persona's Loom namespace.",
        "parameters": {
            "type": "object",
            "properties": {"memory_key": {"type": "string"}},
            "required": ["memory_key"],
        },
    },
    "loom_memory_list": {
        "op": "memory.list",
        "phase": "any",
        "description": "List facts in this persona's Loom namespace.",
        "parameters": {
            "type": "object",
            "properties": {"prefix": {"type": "string"}},
        },
    },
    "loom_memory_search": {
        "op": "memory.search",
        "phase": "any",
        "description": "Search this persona's Loom namespace. HTTP memory.search.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}


def create_adapter(options, work_dir):
    return ClickHouseLoomAdapter(options, work_dir)


def _source_hash() -> str:
    digest = hashlib.sha256()
    for name in ("adapter.py", "loom_api.py"):
        digest.update((Path(__file__).with_name(name)).read_bytes())
    return digest.hexdigest()


def _json_text(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _content_sha256(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def _entry_row(entry: dict) -> dict:
    key = entry.get("memory_key")
    if not isinstance(key, str) or not key:
        raise LoomError("memory.list entry is missing memory_key")
    content = entry.get("content_sha256")
    if not isinstance(content, str) or not content:
        content = _content_sha256(entry.get("value"))
    return {
        "memory_key": key,
        "memory_id": str(entry.get("memory_id") or ""),
        "version": entry.get("version"),
        "content_sha256": content,
    }


def _entries_sha256(rows: list[dict]) -> str:
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _openai_function(name: str, description: str, parameters: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters or {"type": "object", "properties": {}},
        },
    }


def _app_parameters(tool) -> dict:
    schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None)
    if isinstance(schema, dict):
        return schema
    return {"type": "object", "properties": {}}


def _tool_result_text(result) -> str:
    if getattr(result, "isError", False):
        return _json_text({"error": _content_parts(result)})
    return _content_parts(result)


def _content_parts(result) -> str:
    content = getattr(result, "content", None)
    if content is None:
        return _json_text(result)
    parts = []
    for item in content:
        text = getattr(item, "text", None)
        if text is None and isinstance(item, dict):
            text = item.get("text")
        parts.append(text if isinstance(text, str) else _json_text(item))
    return "\n".join(parts)


def _api_messages(recorded: list[dict]) -> list[dict]:
    messages = []
    for message in recorded:
        role = message["role"]
        if role == "assistant" and message.get("tool_calls"):
            messages.append({
                "role": "assistant",
                "content": message.get("content") or None,
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call["arguments"], sort_keys=True),
                        },
                    }
                    for call in message["tool_calls"]
                ],
            })
        elif role == "tool":
            messages.append({
                "role": "tool",
                "tool_call_id": message["tool_call_id"],
                "content": message.get("content") or "",
            })
        else:
            messages.append({"role": role, "content": message.get("content") or ""})
    return messages


def _parse_completion(payload: dict) -> dict:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LoomError("Model response did not include choices")
    message = choices[0].get("message") or {}
    usage = payload.get("usage")
    if not isinstance(usage, dict) or not usage:
        raise LoomError("Model response did not include usage")
    tool_calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or call
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments else {}
        if not isinstance(arguments, dict):
            raise LoomError("Tool arguments must be a JSON object")
        name = function.get("name")
        call_id = call.get("id") or call.get("call_id")
        if not isinstance(name, str) or not name or not isinstance(call_id, str) or not call_id:
            raise LoomError("Tool call is missing an id or name")
        tool_calls.append({"id": call_id, "name": name, "arguments": arguments})
    recorded = {"role": "assistant", "usage": usage}
    content = message.get("content")
    if isinstance(content, str):
        recorded["content"] = content
    elif content is not None:
        recorded["content"] = _json_text(content)
    if tool_calls:
        recorded["tool_calls"] = tool_calls
    if "content" not in recorded and not tool_calls:
        raise LoomError("Model message was empty")
    return recorded


class OpenAIChatClient:
    def __init__(self, base_url: str, api_key: str, transport):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.transport = transport

    def complete(self, payload: dict) -> dict:
        return self.transport.request(
            "POST",
            self.base_url + "/chat/completions",
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            body=payload,
        )


class PersonaSession:
    """One persona's Loom calls, bound to a single namespace and token role."""

    def __init__(self, client: LoomClient, *, persona: str, namespace: str, token: str, role: str):
        self.client = client
        self.persona = persona
        self.namespace = namespace
        self.token = token
        self.role = role

    @property
    def scope(self) -> str:
        return self.client.scope(self.namespace)

    def call(self, op: str, body: dict | None = None) -> dict:
        if op in WRITER_OPS and self.role != "writer":
            raise LoomReadOnlyError(
                f"{self.persona} is bound to a viewer token and cannot call {op}"
            )
        payload = dict(body or {})
        payload["org"] = self.client.org
        payload["namespace"] = self.namespace
        if op == "memory.search":
            payload["agent"] = "*"
            payload["namespace_scope"] = "this"
            payload["auto_touch"] = False
        return self.client.op(op, payload, token=self.token, namespace=self.namespace)


class ClickHouseLoomAdapter:
    def __init__(self, options, work_dir, *, transport=None, llm=None, apps_connector=None):
        if options is None:
            options = {}
        if not isinstance(options, dict):
            raise ValueError("Adapter options must be a mapping")
        unknown = set(options) - ALLOWED_OPTIONS
        if unknown:
            raise ValueError(f"Unknown adapter options: {', '.join(sorted(unknown))}")
        memory_cost = options.get("memory_cost_usd", MEMORY_COST_USD)
        if memory_cost != 0 and memory_cost != 0.0:
            raise ValueError("Self-hosted ClickHouse Loom memory_cost_usd must be 0")
        if options.get("namespace_kind", "memory") != "memory":
            raise ValueError("Persona namespaces must be registered with kind memory")
        if options.get("provider", PROVIDER) != PROVIDER:
            raise ValueError("This adapter speaks an OpenAI compatible chat API")
        self.options = dict(options)
        self.work_dir = Path(work_dir)
        self.model = str(options.get("model") or MODEL)
        self.reasoning_effort = str(options.get("reasoning_effort") or "medium")
        self.agent_name = str(options.get("agent_name") or "dolphinbench")
        self.namespace_prefix = str(options.get("namespace_prefix") or "dolphinbench")
        self.max_turns = int(options.get("max_turns") or 8)
        self.ttl_seconds = int(options.get("ttl_seconds") or 30 * 24 * 3600)
        self.index_timeout = float(options.get("index_timeout_seconds") or 120)
        self.index_poll = float(options.get("index_poll_seconds") or 0.25)
        self._transport = transport
        self._llm = llm
        self._apps_connector = apps_connector
        self._pricing = None
        self._client = None
        self._resolved = None

    def identity(self) -> dict:
        namespaces = {persona: self._namespace(persona) for persona in PERSONAS}
        return {
            "adapter": "clickhouse-loom",
            "source_sha256": _source_hash(),
            "provider": PROVIDER,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "deployment": self.options.get("deployment", "self-hosted"),
            "auth": self.options.get("auth", "auto"),
            "memory": {
                "provider": "clickhouse-loom",
                "deployment": "self-hosted",
                "supports": ["server", "lite"],
                "namespace_kind": "memory",
                "namespaces": namespaces,
                "memory_cost_usd": MEMORY_COST_USD,
                "code_scope_header": CODE_SCOPE_HEADER,
                "mcp_path": "/mcp",
            },
            "env": {
                "api_key": self.options.get("api_key_env", "OPENAI_API_KEY"),
                "base_url": self.options.get("base_url_env", "OPENAI_BASE_URL"),
                "loom_url": self.options.get("loom_url_env", "LOOM_URL"),
                "loom_api_key": self.options.get("loom_api_key_env", "LOOM_API_KEY"),
                "loom_org": self.options.get("loom_org_env", "LOOM_ORG"),
                "loom_owner_email": self.options.get("loom_owner_email_env", "LOOM_OWNER_EMAIL"),
            },
        }

    def run_interaction(self, request) -> InteractionRecord:
        try:
            return asyncio.run(self._run(request))
        except LoomError as exc:
            raise ValueError(str(exc)) from exc

    async def _run(self, request) -> InteractionRecord:
        if request.persona not in PERSONAS:
            raise ValueError(f"Unknown persona: {request.persona}")
        if request.phase not in {"ingestion", "tests"}:
            raise ValueError(f"Unknown phase: {request.phase}")
        record = self._ensure_persona(request.persona)
        if request.phase == "tests" and not record.get("frozen"):
            raise ValueError(f"Freeze {request.persona} before evaluation")
        if request.phase == "ingestion" and record.get("frozen"):
            raise ValueError(f"Ingestion for {request.persona} is closed after freeze")
        session = self._session(request.persona, "viewer" if request.phase == "tests" else "writer")
        connector = self._apps_connector
        if connector is None:
            from examples.mcp_connection import connect_apps
            connector = connect_apps
        async with connector(request.apps) as apps:
            listed = await apps.list_tools()
            app_tools = list(getattr(listed, "tools", listed) or [])
            return await self._agent(request, app_tools, apps.call_tool, session)

    async def _agent(self, request, app_tools, call_app, session: PersonaSession) -> InteractionRecord:
        tool_defs = self._tool_defs(request.phase, app_tools)
        settings = {
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "system_prompt": SYSTEM_PROMPT,
            "tools": tool_defs,
        }
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": request.dated_message},
        ]
        names = {item["function"]["name"] for item in tool_defs}
        for _turn in range(self.max_turns):
            payload = {
                "model": self.model,
                "messages": _api_messages(messages),
                "tools": tool_defs,
                "reasoning_effort": self.reasoning_effort,
            }
            completion = self._chat().complete(payload)
            recorded = _parse_completion(completion)
            messages.append(recorded)
            self._record_cost(request, recorded["usage"])
            calls = recorded.get("tool_calls") or []
            if not calls:
                return InteractionRecord(settings, messages)
            for call in calls:
                if call["name"] not in names and call["name"] not in LOOM_TOOLS:
                    body = {"error": f"Unknown tool {call['name']}"}
                else:
                    body = await self._dispatch(request, session, call_app, call)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": body if isinstance(body, str) else _json_text(body),
                })
        raise LoomError(f"Agent exceeded {self.max_turns} turns for {request.interaction_id}")

    async def _dispatch(self, request, session: PersonaSession, call_app, call: dict):
        spec = LOOM_TOOLS.get(call["name"])
        if spec is not None:
            if request.phase != "ingestion" and spec["op"] in WRITER_OPS:
                return {
                    "error": "read_only",
                    "message": "Evaluation is bound to a viewer token and cannot write Loom memory.",
                }
            try:
                return session.call(spec["op"], self._loom_arguments(request, spec["op"], call["arguments"]))
            except LoomReadOnlyError as exc:
                return {"error": "read_only", "message": str(exc)}
        try:
            result = await call_app(call["name"], call["arguments"])
        except Exception as exc:
            return {"error": str(exc)}
        return _tool_result_text(result)

    def _loom_arguments(self, request, op: str, arguments: dict) -> dict:
        blocked = {"org", "namespace", "agent", "authorization", "saves_to"}
        body = {key: value for key, value in arguments.items() if key not in blocked}
        body["agent"] = "*" if op in {"memory.search", "memory.list"} else self.agent_name
        if op == "memory.set":
            if not isinstance(body.get("memory_key"), str) or not isinstance(body.get("value"), str):
                raise LoomError("memory.set requires memory_key and value strings")
            body["user_id"] = request.persona
            body["session_id"] = request.interaction_id
            body.setdefault("memory_type", "semantic")
            body.setdefault("confidence", 1.0)
            body.setdefault("source_trace", f"conversation:{request.interaction_id}")
        elif op == "memory.get":
            body["user_id"] = request.persona
        elif op == "memory.search":
            body["user_id"] = request.persona
        elif op == "memory.list":
            body["agent"] = "*"
            body["user_id"] = "*"
            body["session_id"] = "*"
        return body

    def _tool_defs(self, phase: str, app_tools) -> list[dict]:
        tools = []
        for name, spec in LOOM_TOOLS.items():
            if spec["phase"] == "ingestion" and phase != "ingestion":
                continue
            tools.append(_openai_function(name, spec["description"], spec["parameters"]))
        for tool in app_tools:
            tools.append(_openai_function(
                tool.name,
                getattr(tool, "description", "") or "",
                _app_parameters(tool),
            ))
        return tools

    def freeze(self, persona: str) -> dict:
        try:
            return self._freeze(persona)
        except LoomError as exc:
            raise ValueError(str(exc)) from exc

    def _freeze(self, persona: str) -> dict:
        if persona not in PERSONAS:
            raise ValueError(f"Unknown persona: {persona}")
        record = self._ensure_persona(persona)
        if record.get("frozen"):
            snapshot = self._snapshot(self._session(persona, "viewer"))
            checkpoint = self._checkpoint(record, snapshot)
            if not self._same_checkpoint(record.get("checkpoint"), checkpoint):
                raise ValueError(f"Frozen checkpoint changed for {persona}")
            return checkpoint
        settled = self._wait_until_settled(self._session(persona, "writer"))
        self._mint_viewer(persona)
        state = self._state()
        record = state["personas"][persona]
        snapshot = self._snapshot(self._session(persona, "viewer"))
        if snapshot["entries_sha256"] != settled["entries_sha256"] or snapshot["entry_count"] != settled["entry_count"]:
            raise LoomError(f"Viewer snapshot does not match settled memory for {persona}")
        checkpoint = self._checkpoint(record, snapshot)
        record["frozen"] = True
        record["checkpoint"] = checkpoint
        self._save_state(state)
        return checkpoint

    def verify_checkpoint(self, persona: str, checkpoint: dict) -> None:
        try:
            self._verify(persona, checkpoint)
        except LoomError as exc:
            raise ValueError(str(exc)) from exc

    def _verify(self, persona: str, checkpoint: dict) -> None:
        if persona not in PERSONAS:
            raise ValueError(f"Unknown persona: {persona}")
        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must be a JSON object")
        record = self._ensure_persona(persona)
        if not record.get("frozen"):
            raise ValueError(f"{persona} has no frozen viewer binding")
        binding = checkpoint.get("token_binding")
        if not isinstance(binding, dict) or binding.get("role") != "viewer":
            raise ValueError(f"Checkpoint for {persona} is not bound to a viewer token")
        if binding.get("scope") != self._client_for().scope(record["namespace"]):
            raise ValueError(f"Checkpoint scope does not match {persona}")
        if binding.get("saves_to") not in ("", None):
            raise ValueError(f"Viewer binding for {persona} still has saves_to")
        whoami = self._whoami(record["viewer"]["token"], record["namespace"])
        self._check_whoami(whoami, record, role="viewer")
        if whoami.get("authenticated") is False and record.get("auth") != "off":
            raise ValueError(f"Viewer token for {persona} is not authenticated")
        if record.get("auth") == "required" and whoami.get("authenticated") is False:
            raise ValueError(f"Viewer token for {persona} is not authenticated")
        snapshot = self._snapshot(self._session(persona, "viewer"))
        live = self._checkpoint(record, snapshot)
        if not self._same_checkpoint(checkpoint, live):
            self._raise_drift(persona, checkpoint, live)

    def total_cost_usd(self, phase: str) -> float:
        if phase not in {"ingestion", "tests"}:
            raise ValueError(f"Unknown phase: {phase}")
        path = self._cost_path
        if not path.is_file():
            raise ValueError(f"Missing cost ledger for {phase}")
        parts = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("phase") != phase:
                continue
            memory_cost = row.get("memory_cost_usd")
            if memory_cost != 0 and memory_cost != 0.0:
                raise ValueError("Self-hosted ClickHouse Loom memory cost must be 0")
            parts.append(row["llm_cost_usd"])
            parts.append(memory_cost)
        if not parts:
            raise ValueError(f"Missing cost ledger rows for {phase}")
        return check_total_cost(math.fsum(parts), phase)

    def mcp_binding(self, persona: str) -> dict:
        record = self._ensure_persona(persona)
        active = record["viewer"] if record.get("frozen") else record["writer"]
        headers = {CODE_SCOPE_HEADER: self._client_for().scope(record["namespace"])}
        if active.get("token"):
            headers["Authorization"] = f"Bearer {active['token']}"
        return {"url": self._loom_url() + "/mcp", "headers": headers}

    def _chat(self):
        if self._llm is not None:
            return self._llm
        api_key = self._env(self.options.get("api_key_env", "OPENAI_API_KEY"))
        if not api_key:
            raise LoomError("Set OPENAI_API_KEY for the OpenAI compatible model endpoint")
        base_url = self.options.get("base_url") or self._env(self.options.get("base_url_env", "OPENAI_BASE_URL"))
        if not base_url:
            base_url = "https://api.openai.com/v1"
        return OpenAIChatClient(base_url, api_key, self._transport or UrllibTransport())

    def _record_cost(self, request, usage: dict) -> None:
        counts = token_counts(usage)
        priced = {
            "input_tokens": counts["input_tokens"],
            "output_tokens": counts["output_tokens"],
            "cache_read_input_tokens": counts["cache_read_input_tokens"],
            "cache_creation_input_tokens": counts["cache_creation_input_tokens"],
        }
        if self._pricing is None:
            self._pricing = load_pricing()
        llm_cost = compute_call_cost(priced, self.model, self._pricing)
        row = {
            "phase": request.phase,
            "persona": request.persona,
            "interaction_id": request.interaction_id,
            "model": self.model,
            "usage": usage,
            "llm_cost_usd": llm_cost,
            "memory_cost_usd": MEMORY_COST_USD,
        }
        path = self._cost_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _namespace(self, persona: str) -> str:
        return f"{self.namespace_prefix}-{persona}"

    def _auth_mode(self) -> str:
        deployment = self.options.get("deployment", "self-hosted")
        auth = self.options.get("auth", "auto")
        if deployment not in {"self-hosted", "server", "lite"}:
            raise ValueError("deployment must be self-hosted, server, or lite")
        if auth not in {"auto", "required", "off"}:
            raise ValueError("auth must be auto, required, or off")
        if auth == "required":
            return "required"
        if auth == "off":
            return "off"
        if deployment == "server":
            return "required"
        if deployment == "lite":
            return "off"
        return "required" if self._admin_token() else "off"

    def _env(self, name: str) -> str:
        if not name:
            return ""
        return os.environ.get(name, "").strip()

    def _admin_token(self) -> str:
        return self._env(self.options.get("loom_api_key_env", "LOOM_API_KEY"))

    def _loom_url(self) -> str:
        direct = self.options.get("loom_url")
        if isinstance(direct, str) and direct.strip():
            return direct.strip().rstrip("/")
        url = self._env(self.options.get("loom_url_env", "LOOM_URL"))
        if not url:
            raise LoomError("Set LOOM_URL to the self-hosted ClickHouse Loom server")
        return url.rstrip("/")

    def _org_name(self) -> str:
        direct = self.options.get("org")
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
        org = self._env(self.options.get("loom_org_env", "LOOM_ORG"))
        if not org:
            raise LoomError("Set LOOM_ORG to the org that holds the persona namespaces")
        return org

    def _owner_email(self) -> str:
        direct = self.options.get("owner_email")
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
        email = self._env(self.options.get("loom_owner_email_env", "LOOM_OWNER_EMAIL"))
        if email:
            return email
        if self._auth_mode() == "off":
            return "you"
        raise LoomError("Set LOOM_OWNER_EMAIL to the owner of the persona namespaces")

    def _client_for(self) -> LoomClient:
        if self._client is None:
            org = self._org_name()
            self._client = LoomClient(self._loom_url(), org, self._transport or UrllibTransport())
        return self._client

    def _state_path(self) -> Path:
        return self.work_dir / "loom-state" / "bindings.json"

    @property
    def _cost_path(self) -> Path:
        return self.work_dir / "loom-state" / "costs.jsonl"

    def _state(self) -> dict:
        path = self._state_path()
        if not path.is_file():
            return {"version": 1, "org": self._org_name(), "auth": self._auth_mode(), "personas": {}}
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("org") != self._org_name():
            raise LoomError("Loom org changed; use a new output directory")
        return state

    def _save_state(self, state: dict) -> None:
        path = self._state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(state, indent=2, sort_keys=True, allow_nan=False).encode()
        temporary = path.with_suffix(".json.tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(descriptor, payload)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.replace(temporary, path)
        os.chmod(path, 0o600)

    def _persona_record(self, persona: str) -> dict:
        state = self._state()
        try:
            return state["personas"][persona]
        except KeyError as exc:
            raise LoomError(f"{persona} has no Loom binding") from exc

    def _ensure_persona(self, persona: str) -> dict:
        state = self._state()
        if persona in state["personas"]:
            return state["personas"][persona]
        if self._auth_mode() == "required" and not self._admin_token():
            raise LoomError("Set LOOM_API_KEY to an org admin token before opening persona namespaces")
        namespace = self._namespace(persona)
        client = self._client_for()
        admin = self._admin_token() if self._auth_mode() == "required" else ""
        client.register_namespace(
            {
                "org": client.org,
                "namespace": namespace,
                "owner_email": self._owner_email(),
                "kind": "memory",
                "description": f"DolphinBench memory namespace for {persona}",
                "visibility": "private",
                "join_policy": "closed",
                "active": True,
                "tags": ["dolphinbench", persona],
            },
            token=admin,
            namespace=namespace,
        )
        if self._auth_mode() == "required":
            writer = self._mint(persona, "writer", namespace)
        else:
            writer = {"token": "", "role": "writer", "saves_to": namespace, "authenticated": False}
        record = {
            "namespace": namespace,
            "auth": self._auth_mode(),
            "frozen": False,
            "writer": writer,
            "viewer": None,
            "checkpoint": None,
        }
        state["personas"][persona] = record
        state["auth"] = self._auth_mode()
        self._save_state(state)
        listed = self._session(persona, "writer").call("memory.list", {
            "agent": "*",
            "user_id": "*",
            "session_id": "*",
            "count_only": True,
        })
        total = int(listed.get("total") or 0)
        if total != 0:
            raise LoomError(f"Namespace {namespace} is not empty")
        return self._persona_record(persona)

    def _mint(self, persona: str, role: str, namespace: str) -> dict:
        body = {
            "name": f"dolphinbench-{persona}-{role}",
            "namespaces": [namespace],
            "roles": [role],
            "consumer": "dolphinbench",
            "ttl_seconds": self.ttl_seconds,
        }
        if role == "writer":
            body["saves_to"] = namespace
        minted = self._client_for().mint_token(
            body, token=self._admin_token(), namespace=namespace,
        )
        token = minted.get("token") or minted.get("access_token") or minted.get("jwt")
        if not isinstance(token, str) or not token:
            raise LoomError(f"Token mint for {persona} {role} did not return a token")
        whoami = self._whoami(token, namespace)
        claims = self._check_whoami(whoami, {"namespace": namespace, "auth": "required"}, role=role)
        if role == "writer" and claims["saves_to"] != namespace:
            raise LoomError(f"Writer token for {persona} is not saved to {namespace}")
        if role == "viewer" and claims["saves_to"] not in ("", None):
            raise LoomError(f"Viewer token for {persona} must not set saves_to")
        return {
            "token": token,
            "role": role,
            "saves_to": claims["saves_to"] or "",
            "authenticated": True,
            "namespaces": claims["namespaces"],
        }

    def _mint_viewer(self, persona: str) -> None:
        state = self._state()
        record = state["personas"][persona]
        if record.get("viewer"):
            return
        namespace = record["namespace"]
        if record.get("auth") == "required":
            record["viewer"] = self._mint(persona, "viewer", namespace)
        else:
            record["viewer"] = {
                "token": "",
                "role": "viewer",
                "saves_to": "",
                "authenticated": False,
                "namespaces": [namespace],
            }
        self._save_state(state)

    def _whoami(self, token: str, namespace: str) -> dict:
        return self._client_for().whoami(token=token or "", namespace=namespace)

    def _check_whoami(self, whoami: dict, record: dict, *, role: str) -> dict:
        namespace = record["namespace"]
        authenticated = whoami.get("authenticated") is not False and bool(whoami.get("namespaces") or whoami.get("roles") or whoami.get("ns_roles"))
        if record.get("auth") == "off":
            if whoami.get("authenticated") is not False:
                raise LoomError("Single user Loom reported an authenticated token")
            return {"role": role, "namespaces": [namespace], "saves_to": "" if role == "viewer" else namespace}
        if not authenticated:
            raise LoomError(f"Token for {namespace} is not authenticated")
        if whoami.get("org") not in (None, self._client_for().org):
            raise LoomError(f"Token org does not match {self._client_for().org}")
        namespaces = whoami.get("namespaces")
        ns_roles = whoami.get("ns_roles") if isinstance(whoami.get("ns_roles"), dict) else None
        roles = whoami.get("roles") if isinstance(whoami.get("roles"), list) else []
        if ns_roles is not None:
            if set(ns_roles) != {namespace} or ns_roles.get(namespace) != role:
                raise LoomError(f"Token for {namespace} is not scoped as {role}")
            namespaces = list(ns_roles)
        elif namespaces != [namespace] or role not in roles or any(item != role for item in roles):
            raise LoomError(f"Token for {namespace} is not scoped as {role}")
        saves_to = whoami.get("saves_to", "")
        if role == "writer" and saves_to != namespace:
            raise LoomError(f"Writer token saves_to must be {namespace}")
        if role == "viewer" and saves_to not in ("", None):
            raise LoomError("Viewer token must not set saves_to")
        return {"role": role, "namespaces": [namespace], "saves_to": saves_to or ""}

    def _session(self, persona: str, role: str) -> PersonaSession:
        record = self._persona_record(persona)
        binding = record["viewer"] if role == "viewer" else record["writer"]
        if not binding or binding.get("role") != role:
            raise LoomError(f"{persona} has no {role} binding")
        return PersonaSession(
            self._client_for(),
            persona=persona,
            namespace=record["namespace"],
            token=binding.get("token") or "",
            role=role,
        )

    def _wait_until_settled(self, session: PersonaSession) -> dict:
        previous = None
        deadline = time.monotonic() + self.index_timeout
        while True:
            status = session.call("memory.extraction_status", {
                "agent": "*",
                "user_id": "*",
                "session_id": "*",
            })
            pending = int(status.get("pending") or 0)
            failed = int(status.get("failed") or 0)
            if failed:
                raise LoomError(f"Loom extraction failed in {session.namespace}")
            snapshot = self._snapshot(session)
            digest = snapshot["entries_sha256"]
            if pending == 0 and digest == previous:
                return snapshot
            moved = previous is not None and digest != previous
            previous = digest if pending == 0 else None
            if time.monotonic() >= deadline:
                raise LoomError(f"Loom indexing did not settle for {session.namespace}")
            if pending > 0 or moved:
                time.sleep(self.index_poll)

    def _snapshot(self, session: PersonaSession) -> dict:
        offset = 0
        collected = []
        reported_total = None
        namespace_version = None
        while True:
            page = session.call("memory.list", {
                "agent": "*",
                "user_id": "*",
                "session_id": "*",
                "limit": 100,
                "offset": offset,
                "fields": ["memory_key", "memory_id", "version", "content_sha256", "value"],
            })
            if page.get("unchanged"):
                raise LoomError("memory.list returned unchanged without a prior version")
            reported_total = page.get("total", reported_total)
            namespace_version = page.get("namespace_version", namespace_version)
            entries = page.get("entries") or []
            if not isinstance(entries, list):
                raise LoomError("memory.list entries must be a list")
            collected.extend(_entry_row(entry) for entry in entries)
            if not page.get("truncated"):
                break
            step = page.get("rows_read")
            if not isinstance(step, int) or step <= 0:
                step = len(entries)
            if step <= 0:
                raise LoomError("memory.list truncated without a page advance")
            offset += step
            if offset > 100000:
                raise LoomError("memory.list page limit exceeded")
        rows = sorted(collected, key=lambda item: item["memory_key"])
        if reported_total is not None and int(reported_total) != len(rows):
            raise LoomError(
                f"memory.list total {reported_total} does not match {len(rows)} entries in {session.namespace}"
            )
        return {
            "entries": rows,
            "entry_count": len(rows),
            "entries_sha256": _entries_sha256(rows),
            "namespace_version": None if namespace_version is None else str(namespace_version),
        }

    def _checkpoint(self, record: dict, snapshot: dict) -> dict:
        viewer = record["viewer"]
        namespace = record["namespace"]
        saves_to = "" if viewer.get("role") == "viewer" else viewer.get("saves_to") or ""
        return {
            "version": 1,
            "provider": "clickhouse-loom",
            "org": self._client_for().org,
            "namespace": namespace,
            "kind": "memory",
            "entry_count": snapshot["entry_count"],
            "entries_sha256": snapshot["entries_sha256"],
            "namespace_version": snapshot.get("namespace_version"),
            "entries": snapshot["entries"],
            "token_binding": {
                "role": "viewer",
                "org": self._client_for().org,
                "namespaces": [namespace],
                "saves_to": saves_to,
                "scope": self._client_for().scope(namespace),
                "header": CODE_SCOPE_HEADER,
                "authenticated": bool(viewer.get("authenticated")),
                "auth": record.get("auth"),
            },
        }

    def _same_checkpoint(self, left: dict | None, right: dict) -> bool:
        if not isinstance(left, dict):
            return False
        keys = (
            "org", "namespace", "kind", "entry_count", "entries_sha256",
            "namespace_version", "entries", "token_binding",
        )
        return all(left.get(key) == right.get(key) for key in keys)

    def _raise_drift(self, persona: str, checkpoint: dict, live: dict) -> None:
        expected = {row["memory_key"]: row for row in checkpoint.get("entries") or []}
        found = {row["memory_key"]: row for row in live.get("entries") or []}
        missing = sorted(set(expected) - set(found))
        extra = sorted(set(found) - set(expected))
        changed = sorted(key for key in expected.keys() & found.keys() if expected[key] != found[key])
        details = []
        if checkpoint.get("entry_count") != live.get("entry_count"):
            details.append(
                f"entry count {checkpoint.get('entry_count')} to {live.get('entry_count')}"
            )
        if missing:
            details.append("missing " + ", ".join(missing))
        if extra:
            details.append("extra " + ", ".join(extra))
        if changed:
            details.append("changed " + ", ".join(changed))
        if checkpoint.get("entries_sha256") != live.get("entries_sha256"):
            details.append("entries hash changed")
        if checkpoint.get("token_binding") != live.get("token_binding"):
            details.append("viewer token binding changed")
        reason = "; ".join(details) or "checkpoint does not match live memory"
        raise ValueError(f"Checkpoint drift for {persona}: {reason}")
