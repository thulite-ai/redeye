#!/usr/bin/env python3
"""Example: 3-Tier Deterministic Decision Cascade (Zero-Dep Stdlib Adapter).

Tier 1 (Local, ~8 ms, $0, 0-egress):  Redeye-Tiny-25M (`redeye decide --kit`)
Tier 2 (Local, ~60 ms, $0, 0-egress): Redeye-Base-150M (`--deep-kit`, automatic inside Redeye)
Tier 3 (Optional, caller-controlled): External HTTP decider (e.g. cloud Decisions API or
                                      local Slipstone/vLLM) called ONLY when both local
                                      tiers return `"escalate": true`.

Redeye's core binary remains 100% offline, `#![no_std]`, zero-dependency, and 0-ULP deterministic.
This script lives strictly in `examples/` as an opt-in caller adapter.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from typing import Any


def run_local_redeye_decide(
    *,
    redeye_bin: str,
    primary_kit: str,
    deep_kit: str | None,
    questions_json: str,
    content: str,
    task: str | None,
    abstain_below: float,
    min_margin: float,
    threads: int,
    daemon: str = "auto",
    socket: str | None = None,
) -> dict[str, Any]:
    cmd = [
        redeye_bin,
        "decide",
        "-",
        "--kit",
        primary_kit,
        "--questions-json",
        questions_json,
        "--abstain-below",
        str(abstain_below),
        "--min-margin",
        str(min_margin),
        "--threads",
        str(threads),
        "--daemon",
        daemon,
        "--json",
    ]
    if socket:
        cmd.extend(["--socket", socket])
    if deep_kit:
        cmd.extend(["--deep-kit", deep_kit])
    if task:
        cmd.extend(["--task", task])
    proc = subprocess.run(cmd, input=content, capture_output=True, text=True, check=False)
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"redeye decide refused ({proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def call_external_http_decider(
    endpoint_url: str,
    bearer_token: str | None,
    payload: dict[str, Any],
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Optional Tier 3 HTTP escalation hook (any caller-configured Decisions endpoint)."""
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    req = urllib.request.Request(endpoint_url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description="3-tier Redeye local -> deep-kit -> optional HTTP cascade")
    ap.add_argument("--redeye-bin", default="redeye")
    ap.add_argument("--kit", required=True, help="Primary local v4 kit (e.g. redeye-e-25m-0.4)")
    ap.add_argument("--deep-kit", default=None, help="Optional local deep v4 kit (e.g. redeye-e-150m-0.4)")
    ap.add_argument("--questions-json", required=True, help="Shared-context typed questions JSON file")
    ap.add_argument("--task", default=None)
    ap.add_argument("--abstain-below", type=float, default=0.80)
    ap.add_argument("--min-margin", type=float, default=0.25)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument(
        "--daemon",
        choices=("off", "auto", "require"),
        default="auto",
        help="Use resident `redeye daemon` when available (default: auto; enables BLAKE3 option-vector cache)",
    )
    ap.add_argument("--socket", default=None, help="Optional Unix socket path for `redeye daemon`")
    ap.add_argument(
        "--escalate-url",
        default=None,
        help="Optional Tier 3 HTTP Decisions endpoint called ONLY when local tiers return escalate=true",
    )
    ap.add_argument(
        "--escalate-token-env",
        default="DECIDER_API_TOKEN",
        help="Environment variable holding optional Bearer token for --escalate-url",
    )
    args = ap.parse_args()

    content = sys.stdin.read()
    local_res = run_local_redeye_decide(
        redeye_bin=args.redeye_bin,
        primary_kit=args.kit,
        deep_kit=args.deep_kit,
        questions_json=args.questions_json,
        content=content,
        task=args.task,
        abstain_below=args.abstain_below,
        min_margin=args.min_margin,
        threads=args.threads,
        daemon=args.daemon,
        socket=args.socket,
    )

    if not local_res.get("escalate", False):
        print(json.dumps({"tier": "local_deep" if local_res.get("cascaded") else "local_primary", "result": local_res}, indent=2))
        return

    if not args.escalate_url:
        # Fail-safe offline handoff: surface exact abstention telemetry without any network egress.
        print(json.dumps({"tier": "abstained_offline", "result": local_res}, indent=2))
        sys.exit(1)

    token = os.environ.get(args.escalate_token_env)
    with open(args.questions_json, "r", encoding="utf-8") as f:
        q_schema = json.load(f)
    ext_res = call_external_http_decider(
        args.escalate_url,
        token,
        {"task": args.task, "content": content, "questions": q_schema.get("questions", q_schema)},
    )
    print(json.dumps({"tier": "external_http_escalated", "local": local_res, "external": ext_res}, indent=2))


if __name__ == "__main__":
    main()
