"""Offline ClickHouse Loom adapter tests. No model or Loom network calls."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
import tempfile
import unittest

import yaml

from harness.adapter import Interaction, load_adapter
from harness.costing import compute_call_cost, load_pricing
from harness.submission import check_messages, check_settings
from integrations.clickhouse_loom.adapter import PERSONAS, ClickHouseLoomAdapter, create_adapter
from integrations.clickhouse_loom.loom_api import CODE_SCOPE_HEADER, LoomHttpError, LoomReadOnlyError

ROOT = Path(__file__).resolve().parents[3]
USAGE = {
    "prompt_tokens": 20,
    "completion_tokens": 8,
    "total_tokens": 28,
    "prompt_tokens_details": {"cached_tokens": 0},
    "completion_tokens_details": {"reasoning_tokens": 0},
}


def completion(content=None, tool_calls=None, usage=None):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
        if content is None:
            message["content"] = None
    return {"choices": [{"message": message}], "usage": usage or dict(USAGE)}


def tool_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


class ScriptedLLM:
    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.payloads = []

    def complete(self, payload):
        self.payloads.append(payload)
        if not self.rounds:
            raise AssertionError("scripted model rounds were exhausted")
        return self.rounds.pop(0)


class FakeApps:
    def __init__(self):
        self.calls = []

    async def list_tools(self):
        tool = SimpleNamespace(
            name="send_email",
            description="Send an email through the simulated app",
            inputSchema={
                "type": "object",
                "properties": {"to": {"type": "string"}, "body": {"type": "string"}},
                "required": ["to", "body"],
            },
        )
        return SimpleNamespace(tools=[tool])

    async def call_tool(self, name, arguments):
        self.calls.append({"name": name, "arguments": arguments})
        return SimpleNamespace(isError=False, content=[SimpleNamespace(text="queued")])


class FakeLoom:
    def __init__(self, *, admin_token="admin-test-token", allow_anonymous=False):
        self.admin_token = admin_token
        self.allow_anonymous = allow_anonymous
        self.calls = []
        self.rows = {}
        self.versions = {}
        self.seq = {}
        self.issued = {}
        self.pending = {}
        self.sticky_pending = False
        self.namespaces = {}

    def request(self, method, url, *, headers, body):
        path = urlsplit(url).path
        self.calls.append({"method": method, "path": path, "headers": dict(headers), "body": body})
        scope = headers.get(CODE_SCOPE_HEADER, "")
        if "/" not in scope:
            raise LoomHttpError(400, path, "missing X-Loom-Code-Scope")
        token = ""
        authorization = headers.get("Authorization", "")
        if authorization:
            prefix, _, token = authorization.partition(" ")
            if prefix != "Bearer" or not token:
                raise LoomHttpError(401, path, "bearer required")
        if body is not None and "org" in body and "namespace" in body:
            if scope != f"{body['org']}/{body['namespace']}":
                raise LoomHttpError(400, path, "scope does not match org and namespace")
        if path == "/v1/namespace.register":
            return self._register(token, body)
        if path == "/v1/admin/token.mint":
            return self._mint(token, scope, body)
        if path == "/v1/whoami":
            return self._whoami(token, scope)
        namespace = body["namespace"]
        self._admit(token, namespace, path)
        if path == "/v1/memory.extraction_status":
            return self._extraction(namespace)
        if path == "/v1/memory.list":
            return self._list(namespace, body)
        if path == "/v1/memory.set":
            return self._set(namespace, body)
        if path == "/v1/memory.search":
            hits = [
                {"memory_key": row["memory_key"], "value": row["value"]}
                for row in self.rows.get(namespace, [])
            ]
            return {"hits": hits, "abstain": not hits}
        if path == "/v1/memory.get":
            for row in self.rows.get(namespace, []):
                if row["memory_key"] == body.get("memory_key"):
                    return {"found": True, **row}
            return {"found": False}
        raise LoomHttpError(404, path, "unexpected loom path")

    def _register(self, token, body):
        if token != self.admin_token and not (self.allow_anonymous and not token):
            raise LoomHttpError(401, "/v1/namespace.register", "admin token required")
        if body.get("kind") != "memory":
            raise LoomHttpError(422, "/v1/namespace.register", "kind must be memory")
        self.namespaces[body["namespace"]] = {
            "kind": body["kind"],
            "org": body["org"],
            "owner_email": body["owner_email"],
        }
        return {
            "registered": True,
            "namespace": body["namespace"],
            "updated_at": "2026-01-01T00:00:00Z",
            "visibility": "private",
        }

    def _mint(self, token, scope, body):
        if token != self.admin_token:
            raise LoomHttpError(401, "/v1/admin/token.mint", "admin token required")
        role = body["roles"][0]
        namespace = body["namespaces"][0]
        if not scope.endswith("/" + namespace):
            raise LoomHttpError(400, "/v1/admin/token.mint", "scope does not match namespace")
        if role == "writer" and body.get("saves_to") != namespace:
            raise LoomHttpError(422, "/v1/admin/token.mint", "writer saves_to")
        if role == "viewer" and "saves_to" in body:
            raise LoomHttpError(422, "/v1/admin/token.mint", "viewer saves_to")
        minted = f"{role}.{namespace}"
        org = scope.split("/", 1)[0]
        self.issued[minted] = {
            "role": role,
            "namespace": namespace,
            "org": org,
            "saves_to": body.get("saves_to", ""),
        }
        return {
            "token": minted,
            "namespaces": [namespace],
            "roles": [role],
            "saves_to": body.get("saves_to", ""),
        }

    def _whoami(self, token, scope):
        if not token:
            if self.allow_anonymous:
                return {"authenticated": False}
            raise LoomHttpError(401, "/v1/whoami", "missing token")
        info = self.issued.get(token)
        if info is None or scope != f"{info['org']}/{info['namespace']}":
            raise LoomHttpError(403, "/v1/whoami", "token scope mismatch")
        payload = {
            "authenticated": True,
            "subject": f"sa:{info['role']}-{info['namespace']}",
            "org": info["org"],
            "namespaces": [info["namespace"]],
            "roles": [info["role"]],
        }
        if info["role"] == "writer":
            payload["saves_to"] = info["saves_to"]
        else:
            payload["saves_to"] = ""
        return payload

    def _admit(self, token, namespace, path):
        if self.allow_anonymous and not token:
            return
        info = self.issued.get(token)
        if info is None or info["namespace"] != namespace:
            raise LoomHttpError(403, path, "namespace token required")
        if path == "/v1/memory.set" and info["role"] != "writer":
            raise LoomHttpError(403, path, "viewer cannot write")

    def _extraction(self, namespace):
        pending = self.pending.get(namespace, 0)
        if pending and not self.sticky_pending:
            self.pending[namespace] = pending - 1
        return {"pending": pending, "failed": 0, "batches": []}

    def _list(self, namespace, body):
        rows = self.rows.get(namespace, [])
        version = self.versions.get(namespace, "0")
        if body.get("count_only"):
            return {"total": len(rows), "entries": [], "namespace_version": version}
        offset = int(body.get("offset") or 0)
        limit = int(body.get("limit") or 100)
        page = rows[offset:offset + limit]
        return {
            "entries": [
                {
                    "memory_key": row["memory_key"],
                    "memory_id": row["memory_id"],
                    "version": row["version"],
                    "value": row["value"],
                }
                for row in page
            ],
            "total": len(rows),
            "truncated": offset + limit < len(rows),
            "rows_read": len(page),
            "namespace_version": version,
        }

    def _set(self, namespace, body):
        self.seq[namespace] = self.seq.get(namespace, 0) + 1
        number = self.seq[namespace]
        row = {
            "memory_key": body["memory_key"],
            "memory_id": f"mem-{namespace}-{number}",
            "version": number,
            "value": body["value"],
        }
        self.rows.setdefault(namespace, []).append(row)
        self.versions[namespace] = str(number)
        return {
            "memory_id": row["memory_id"],
            "memory_key": row["memory_key"],
            "namespace": namespace,
            "version": number,
            "noop": False,
        }


class ClickHouseLoomTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name)
        self.previous_key = os.environ.get("LOOM_API_KEY")
        os.environ["LOOM_API_KEY"] = "admin-test-token"
        self.addCleanup(self._restore_key)
        self.loom = FakeLoom()
        self.apps = FakeApps()

    def _restore_key(self):
        if self.previous_key is None:
            os.environ.pop("LOOM_API_KEY", None)
        else:
            os.environ["LOOM_API_KEY"] = self.previous_key

    def _connect_apps(self, apps):
        @asynccontextmanager
        async def opened(_apps):
            yield self.apps

        return opened(apps)

    def _bind(self, **options):
        llm = options.pop("llm", None)
        adapter = ClickHouseLoomAdapter(
            {
                "org": "acme",
                "loom_url": "http://loom.test",
                "owner_email": "owner@example.com",
                "auth": "required",
                "deployment": "server",
                "index_timeout_seconds": 5,
                "index_poll_seconds": 0.01,
                **options,
            },
            self.work,
            transport=self.loom,
            llm=llm,
            apps_connector=self._connect_apps,
        )
        return adapter

    def _request(self, persona="alex", phase="ingestion", interaction_id="000001", message="Remember the gate code is 2218."):
        return Interaction(
            persona, phase, interaction_id, message, "2024-05-06T07:08:09Z",
            {"command": "python", "args": ["mock_mcp/server.py"], "env": {}}, self.work,
        )

    def _paths(self, suffix):
        return [call for call in self.loom.calls if call["path"].endswith(suffix)]

    def test_identity_is_local_and_has_no_secrets(self):
        os.environ["OPENAI_API_KEY"] = "sk-sentinel-value"
        self.addCleanup(os.environ.pop, "OPENAI_API_KEY", None)

        class Boom:
            def request(self, *args, **kwargs):
                raise AssertionError("identity contacted Loom")

        adapter = ClickHouseLoomAdapter({}, self.work, transport=Boom())
        info = adapter.identity()
        text = json.dumps(info)
        self.assertEqual(info["model"], "gpt-5.6-luna")
        self.assertEqual(info["provider"], "openai-compatible")
        self.assertEqual(info["memory"]["namespace_kind"], "memory")
        self.assertEqual(info["memory"]["memory_cost_usd"], 0.0)
        self.assertEqual(info["memory"]["code_scope_header"], "X-Loom-Code-Scope")
        self.assertEqual(
            info["memory"]["namespaces"],
            {"morgan": "dolphinbench-morgan", "alex": "dolphinbench-alex", "riley": "dolphinbench-riley"},
        )
        self.assertNotIn("sk-sentinel-value", text)
        self.assertNotIn("admin-test-token", text)
        for name in ("identity", "run_interaction", "freeze", "verify_checkpoint", "total_cost_usd"):
            self.assertTrue(callable(getattr(adapter, name)))
        loaded = load_adapter(
            "integrations.clickhouse_loom.adapter:create_adapter", {}, self.work / "loaded",
        )
        self.assertEqual(loaded.identity()["adapter"], "clickhouse-loom")
        self.assertIs(create_adapter({}, self.work / "factory").__class__, ClickHouseLoomAdapter)

    def test_run_yaml_matches_the_runner_schema(self):
        path = ROOT / "integrations" / "clickhouse_loom" / "run.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertEqual(set(config), {"release", "output", "adapter", "options"})
        self.assertEqual(config["adapter"], "integrations.clickhouse_loom.adapter:create_adapter")
        self.assertEqual((path.parent / config["release"]).resolve(), ROOT)
        self.assertEqual(config["options"]["model"], "gpt-5.6-luna")
        self.assertEqual(config["options"]["namespace_kind"], "memory")
        self.assertEqual(config["options"]["memory_cost_usd"], 0)
        for name in ("OPENAI_API_KEY", "LOOM_URL", "LOOM_API_KEY", "LOOM_ORG"):
            self.assertIn(name, json.dumps(config["options"]))
        self.assertNotIn("sk-", path.read_text(encoding="utf-8"))
        adapter = create_adapter(config["options"], self.work / "from-yaml")
        self.assertEqual(adapter.identity()["model"], "gpt-5.6-luna")

    def test_personas_get_distinct_namespaces_scopes_and_tokens(self):
        adapter = self._bind()
        adapter._ensure_persona("alex")
        adapter._session("alex", "writer").call("memory.set", {
            "memory_key": "home/code",
            "value": "The gate code is 2218.",
            "agent": "dolphinbench",
        })
        for persona in PERSONAS:
            if persona != "alex":
                adapter._ensure_persona(persona)
        registers = self._paths("/v1/namespace.register")
        mints = self._paths("/v1/admin/token.mint")
        self.assertEqual(
            [call["body"]["namespace"] for call in registers],
            ["dolphinbench-alex", "dolphinbench-morgan", "dolphinbench-riley"],
        )
        self.assertTrue(all(call["body"]["kind"] == "memory" for call in registers))
        scopes = [call["headers"][CODE_SCOPE_HEADER] for call in registers]
        self.assertEqual(scopes, [
            "acme/dolphinbench-alex",
            "acme/dolphinbench-morgan",
            "acme/dolphinbench-riley",
        ])
        writer_mints = [call for call in mints if call["body"]["roles"] == ["writer"]]
        self.assertEqual(len(writer_mints), 3)
        tokens = []
        for call in writer_mints:
            self.assertEqual(call["body"]["saves_to"], call["body"]["namespaces"][0])
            self.assertEqual(call["headers"]["Authorization"], "Bearer admin-test-token")
            tokens.append(call["body"]["namespaces"][0])
        self.assertEqual(len(set(tokens)), 3)
        issued = {info["namespace"]: token for token, info in self.loom.issued.items() if info["role"] == "writer"}
        self.assertEqual(set(issued), {f"dolphinbench-{persona}" for persona in PERSONAS})
        self.assertEqual(len(self.loom.rows["dolphinbench-alex"]), 1)
        self.assertNotIn("dolphinbench-morgan", self.loom.rows)
        alex_sets = [
            call for call in self._paths("/v1/memory.set")
            if call["body"]["namespace"] == "dolphinbench-alex"
        ]
        self.assertEqual(alex_sets[0]["headers"]["Authorization"], "Bearer writer.dolphinbench-alex")
        self.assertEqual(alex_sets[0]["headers"][CODE_SCOPE_HEADER], "acme/dolphinbench-alex")

    def test_freeze_and_verify_enforce_viewer_binding_and_detect_drift(self):
        adapter = self._bind()
        adapter._ensure_persona("alex")
        self.loom.pending["dolphinbench-alex"] = 1
        adapter._session("alex", "writer").call("memory.set", {
            "memory_key": "home/code",
            "value": "The gate code is 2218.",
            "agent": "dolphinbench",
        })
        adapter._session("alex", "writer").call("memory.set", {
            "memory_key": "work/desk",
            "value": "The spare key is in the blue drawer.",
            "agent": "dolphinbench",
        })
        checkpoint = adapter.freeze("alex")
        self.assertEqual(checkpoint["org"], "acme")
        self.assertEqual(checkpoint["namespace"], "dolphinbench-alex")
        self.assertEqual(checkpoint["kind"], "memory")
        self.assertEqual(checkpoint["entry_count"], 2)
        self.assertEqual(checkpoint["token_binding"]["role"], "viewer")
        self.assertEqual(checkpoint["token_binding"]["saves_to"], "")
        self.assertEqual(checkpoint["token_binding"]["scope"], "acme/dolphinbench-alex")
        self.assertTrue(checkpoint["token_binding"]["authenticated"])
        viewer_mints = [call for call in self._paths("/v1/admin/token.mint") if call["body"]["roles"] == ["viewer"]]
        self.assertEqual(len(viewer_mints), 1)
        self.assertNotIn("saves_to", viewer_mints[0]["body"])
        self.assertEqual(viewer_mints[0]["body"]["namespaces"], ["dolphinbench-alex"])
        adapter.verify_checkpoint("alex", checkpoint)
        lists = [
            call for call in self._paths("/v1/memory.list")
            if call["headers"].get("Authorization") == "Bearer viewer.dolphinbench-alex"
        ]
        self.assertTrue(lists)
        self.assertTrue(all(call["headers"][CODE_SCOPE_HEADER] == "acme/dolphinbench-alex" for call in lists))
        with self.assertRaises(LoomReadOnlyError):
            adapter._session("alex", "viewer").call("memory.set", {
                "memory_key": "home/code",
                "value": "changed",
                "agent": "dolphinbench",
            })
        self.assertEqual(len(self.loom.rows["dolphinbench-alex"]), 2)
        removed = self.loom.rows["dolphinbench-alex"].pop()
        saved_version = self.loom.versions["dolphinbench-alex"]
        with self.assertRaisesRegex(ValueError, "missing work/desk"):
            adapter.verify_checkpoint("alex", checkpoint)
        self.loom.rows["dolphinbench-alex"].append(removed)
        self.loom.versions["dolphinbench-alex"] = saved_version
        adapter.verify_checkpoint("alex", checkpoint)
        self.loom.rows["dolphinbench-alex"].pop(0)
        with self.assertRaisesRegex(ValueError, "missing home/code"):
            adapter.verify_checkpoint("alex", checkpoint)

    def test_verify_rejects_a_writer_token_presented_as_viewer(self):
        adapter = self._bind()
        checkpoint = adapter.freeze("riley")
        adapter.verify_checkpoint("riley", checkpoint)
        path = self.work / "loom-state" / "bindings.json"
        state = json.loads(path.read_text(encoding="utf-8"))
        state["personas"]["riley"]["viewer"]["token"] = state["personas"]["riley"]["writer"]["token"]
        path.write_text(json.dumps(state), encoding="utf-8")
        reloaded = self._bind()
        with self.assertRaisesRegex(ValueError, "not scoped as viewer"):
            reloaded.verify_checkpoint("riley", checkpoint)

    def test_restart_verifies_the_saved_viewer_binding(self):
        adapter = self._bind()
        checkpoint = adapter.freeze("morgan")
        reloaded = self._bind()
        reloaded.verify_checkpoint("morgan", checkpoint)
        self.assertEqual(reloaded.mcp_binding("morgan")["headers"]["Authorization"], "Bearer viewer.dolphinbench-morgan")
        self.assertEqual(reloaded.mcp_binding("morgan")["url"], "http://loom.test/mcp")
        self.assertEqual(
            reloaded.mcp_binding("morgan")["headers"][CODE_SCOPE_HEADER],
            "acme/dolphinbench-morgan",
        )

    def test_indexing_must_settle_before_freeze(self):
        adapter = self._bind(index_timeout_seconds=0.05)
        self.loom.sticky_pending = True
        self.loom.pending["dolphinbench-alex"] = 2
        with self.assertRaisesRegex(ValueError, "did not settle"):
            adapter.freeze("alex")

    def test_run_interaction_records_tools_usage_and_read_only_evaluation(self):
        ingest_llm = ScriptedLLM([
            completion(tool_calls=[
                tool_call("call-set", "loom_memory_set", {
                    "memory_key": "home/code",
                    "value": "The gate code is 2218.",
                }),
                tool_call("call-mail", "send_email", {"to": "sam@example.com", "body": "Gate code 2218"}),
            ]),
            completion(content="Saved the gate code and sent the note."),
        ])
        adapter = self._bind(llm=ingest_llm)
        record = adapter.run_interaction(self._request())
        check_settings(record.settings, "ingest")
        check_messages(record.messages, "ingest")
        self.assertEqual(
            [message["content"] for message in record.messages if message["role"] == "user"],
            ["[2024-05-06T07:08:09Z] Remember the gate code is 2218."],
        )
        self.assertEqual(record.settings["model"], "gpt-5.6-luna")
        self.assertEqual(self.apps.calls, [{
            "name": "send_email",
            "arguments": {"to": "sam@example.com", "body": "Gate code 2218"},
        }])
        sets = self._paths("/v1/memory.set")
        self.assertEqual(len(sets), 1)
        self.assertEqual(sets[0]["headers"]["Authorization"], "Bearer writer.dolphinbench-alex")
        self.assertEqual(sets[0]["body"]["namespace"], "dolphinbench-alex")
        self.assertEqual(sets[0]["body"]["org"], "acme")
        self.assertEqual(sets[0]["body"]["agent"], "dolphinbench")
        self.assertEqual(sets[0]["body"]["user_id"], "alex")
        looked_up = adapter._loom_arguments(
            self._request(), "memory.get", {"memory_key": "home/code", "agent": "*", "user_id": "*"},
        )
        self.assertEqual(looked_up["agent"], "dolphinbench")
        self.assertEqual(looked_up["user_id"], "alex")
        tool_names = [item["function"]["name"] for item in record.settings["tools"]]
        self.assertIn("loom_memory_set", tool_names)
        self.assertIn("send_email", tool_names)
        self.assertEqual(ingest_llm.payloads[0]["model"], "gpt-5.6-luna")
        self.assertEqual(ingest_llm.payloads[0]["reasoning_effort"], "medium")
        priced = compute_call_cost(
            {"input_tokens": 20, "output_tokens": 8, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
            "gpt-5.6-luna",
            load_pricing(),
        )
        self.assertEqual(adapter.total_cost_usd("ingestion"), priced + priced)
        with self.assertRaisesRegex(ValueError, "Missing cost ledger rows for tests"):
            adapter.total_cost_usd("tests")
        ledger = [
            json.loads(line)
            for line in (self.work / "loom-state" / "costs.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertTrue(all(row["memory_cost_usd"] == 0.0 for row in ledger))
        self.assertTrue(all(row["usage"]["prompt_tokens"] == 20 for row in ledger))

        checkpoint = adapter.freeze("alex")
        eval_llm = ScriptedLLM([
            completion(tool_calls=[tool_call("call-write", "loom_memory_set", {
                "memory_key": "home/code",
                "value": "overwrite",
            })]),
            completion(tool_calls=[
                tool_call("call-search", "loom_memory_search", {"query": "gate code"}),
                tool_call("call-mail-2", "send_email", {"to": "sam@example.com", "body": "Still 2218"}),
            ]),
            completion(content="The gate code is unchanged."),
        ])
        adapter._llm = eval_llm
        evaluation = adapter.run_interaction(self._request(
            phase="tests", interaction_id="001", message="Email Sam the gate code.",
        ))
        check_settings(evaluation.settings, "tests")
        check_messages(evaluation.messages, "tests")
        self.assertEqual(len(self._paths("/v1/memory.set")), 1)
        searches = self._paths("/v1/memory.search")
        self.assertEqual(len(searches), 1)
        self.assertEqual(searches[0]["headers"]["Authorization"], "Bearer viewer.dolphinbench-alex")
        self.assertEqual(searches[0]["headers"][CODE_SCOPE_HEADER], "acme/dolphinbench-alex")
        self.assertEqual(searches[0]["body"]["auto_touch"], False)
        self.assertEqual(searches[0]["body"]["namespace_scope"], "this")
        self.assertEqual(searches[0]["body"]["agent"], "*")
        self.assertEqual(searches[0]["body"]["user_id"], "alex")
        write_result = next(
            message for message in evaluation.messages
            if message.get("tool_call_id") == "call-write"
        )
        self.assertIn("read_only", write_result["content"])
        eval_tools = [item["function"]["name"] for item in evaluation.settings["tools"]]
        self.assertNotIn("loom_memory_set", eval_tools)
        self.assertIn("loom_memory_search", eval_tools)
        self.assertEqual(self.loom.rows["dolphinbench-alex"][0]["value"], "The gate code is 2218.")
        self.assertEqual(adapter.mcp_binding("alex")["headers"]["Authorization"], "Bearer viewer.dolphinbench-alex")
        adapter.verify_checkpoint("alex", checkpoint)
        self.assertEqual(adapter.total_cost_usd("tests"), priced + priced + priced)
        reloaded = self._bind()
        self.assertEqual(reloaded.total_cost_usd("ingestion"), adapter.total_cost_usd("ingestion"))
        self.assertEqual(reloaded.total_cost_usd("tests"), adapter.total_cost_usd("tests"))

    def test_lite_freeze_is_read_only_without_a_minted_token(self):
        os.environ.pop("LOOM_API_KEY", None)
        self.loom.allow_anonymous = True
        adapter = self._bind(auth="off", deployment="lite")
        adapter._ensure_persona("alex")
        adapter._session("alex", "writer").call("memory.set", {
            "memory_key": "home/code",
            "value": "The gate code is 2218.",
            "agent": "dolphinbench",
        })
        self.assertFalse(self._paths("/v1/admin/token.mint"))
        self.assertTrue(all("Authorization" not in call["headers"] for call in self.loom.calls))
        self.assertTrue(all(call["headers"][CODE_SCOPE_HEADER].startswith("acme/") for call in self.loom.calls))
        checkpoint = adapter.freeze("alex")
        self.assertEqual(checkpoint["entry_count"], 1)
        self.assertFalse(checkpoint["token_binding"]["authenticated"])
        self.assertEqual(checkpoint["token_binding"]["role"], "viewer")
        self.assertEqual(checkpoint["token_binding"]["auth"], "off")
        adapter.verify_checkpoint("alex", checkpoint)
        with self.assertRaises(LoomReadOnlyError):
            adapter._session("alex", "viewer").call("memory.set", {
                "memory_key": "home/code",
                "value": "changed",
                "agent": "dolphinbench",
            })
        self.loom.rows["dolphinbench-alex"].clear()
        with self.assertRaisesRegex(ValueError, "missing home/code"):
            adapter.verify_checkpoint("alex", checkpoint)

    def test_docs_avoid_dash_punctuation_outside_code(self):
        package = ROOT / "integrations" / "clickhouse_loom"
        for path in package.rglob("*"):
            if path.suffix not in {".py", ".md", ".yaml"}:
                continue
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, str(path))
            self.assertNotIn("\u2013", text, str(path))
            if path.suffix == ".md":
                prose = []
                fenced = False
                for line in text.splitlines():
                    if line.lstrip().startswith("```"):
                        fenced = not fenced
                        continue
                    if not fenced:
                        prose.append(line)
                self.assertNotIn("--", "\n".join(prose), str(path))
            else:
                self.assertNotIn("--", text, str(path))


if __name__ == "__main__":
    unittest.main()
