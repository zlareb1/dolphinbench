# ClickHouse Loom participant

This directory connects DolphinBench to a self-hosted ClickHouse Loom server.
It keeps one empty memory namespace for Morgan, Alex, and Riley, ingests history
with a writer token, and evaluates with a viewer token. The agent loop speaks
the OpenAI compatible chat API used for GPT 5.6 Luna. Simulated apps come from
DolphinBench's local MCP server. Loom memory calls use the HTTP API, with the
same bearer token and `X-Loom-Code-Scope` header a streamable HTTP MCP client
sends to `/mcp`.

Self-hosted Loom memory processing is recorded at `$0.00`. Model cost is the
sum of API reported token usage priced from `pricing/latest.json`. The adapter
does not call `memory.set_from_messages`, so Loom is not asked to run its own
extraction model.

## Prerequisites

- Python 3.11 or later and this repository's `requirements.txt`
- A self-hosted ClickHouse Loom server, either the full server or `clickhouse-loom-lite`
- `OPENAI_API_KEY` for a paid run against GPT 5.6 Luna
- For a team server with authentication on, `LOOM_API_KEY` must be an org admin token that can call `POST /v1/admin/token.mint`

Install the participant dependencies from the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## Start Loom

Loom Lite is the single process server. It listens on `127.0.0.1:7777`, stores data under `~/.loom/lite`, and serves HTTP at `/v1/<op>` and MCP at `/mcp`.

```bash
npx @clickhouse/loom-lite
```

```bash
uvx --python 3.13 clickhouse-loom-lite
```

The full server can be installed with the published installer. It starts Loom and ClickHouse and prints a dashboard URL, usually `http://localhost:7777/`.

```bash
curl -fsSL https://github.com/ClickHouse/loom/releases/latest/download/install.sh -o loom-install.sh
sh loom-install.sh
rm loom-install.sh
```

Both deployments support this adapter.

- Leave `LOOM_API_KEY` unset for Loom Lite and for the default single user server. The adapter still registers each persona namespace with `kind` `memory`. After `freeze`, the evaluation client refuses writer operations locally, because that server does not enforce tokens.
- Set `LOOM_API_KEY` for a team server. The adapter mints one writer token per persona with `saves_to` set to that persona's namespace, then mints a viewer token at `freeze`. Evaluation calls send only the viewer token.

## Environment

Set these in the shell that launches the runner. Do not put the values in `run.yaml`.

```bash
export LOOM_URL="http://127.0.0.1:7777"
export LOOM_ORG="your-org"
export LOOM_OWNER_EMAIL="you@example.com"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="your-openai-key"
# Team server only. Omit this on Loom Lite and on a single user server.
export LOOM_API_KEY="your-org-admin-token"
```

`LOOM_ORG` is the org that will own `dolphinbench-morgan`, `dolphinbench-alex`, and `dolphinbench-riley`. Read it from the server dashboard or from `GET /v1/whoami` rather than guessing. On a single user server, `LOOM_OWNER_EMAIL` may be the single user name `you` when that is what namespace registration accepts.

`OPENAI_BASE_URL` can point at any OpenAI compatible chat completions endpoint, including a Hermes gateway that serves `gpt-5.6-luna`. The default is `https://api.openai.com/v1` when the variable is unset.

## Prepare

From the repository root:

```bash
python -m harness.runner prepare --config integrations/clickhouse_loom/run.yaml
```

Prepare loads the adapter and writes `tmp/clickhouse-loom/run.json`. It does not call the model or Loom.

## Paid run

The next two commands process every history message and all 600 tests. They spend model and grading budget. Run them only after that cost is accepted. Grading still expects `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` for the fixed Azure judge.

```bash
python -m harness.runner ingest --config integrations/clickhouse_loom/run.yaml --confirm-paid-calls
python -m harness.runner evaluate --config integrations/clickhouse_loom/run.yaml --confirm-paid-calls
python -m harness.runner package --config integrations/clickhouse_loom/run.yaml
```

Package writes `tmp/clickhouse-loom/submission.zip` and does not call a model. Completed interactions resume from the output directory. Use a new output directory if the model, Loom org, or adapter code changes.

## Offline checks

Unit tests use a fake Loom server and a fake model. They do not call OpenAI, Anthropic, or a live Loom.

```bash
python -m unittest discover -s tests/unit -t .
```

After a submission zip exists, validate it locally with no model calls:

```bash
python -m harness.export_submission --release . --check tmp/clickhouse-loom/submission.zip
```
