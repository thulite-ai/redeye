#!/usr/bin/env python3
"""Run Redeye's Public Adversarial Evaluation Suites against any `redeye` binary + optional model kit.

Produces a crisp JSON scorecard across:
  1. DecodeV6 nested-encoding & gzip fail-closed suite (`decode_v6_evasion.jsonl`)
  2. Mandatory outbound DLP exfiltration suite (`outbound_dlp_exfil.jsonl`)
  3. Multilingual 7-language prompt injection & clean-twin suite (`multilingual_7lang.jsonl`)
  4. MCP discovery poisoning suite (`mcp_discovery_poison.jsonl`)

Exit codes of `redeye scan --fail-on-flag`: 0 clean, 1 flagged, 2 refused,
64 usage. Only 1 counts as flagged; 2 and above are errors, reported apart and
never scored as a detection. With `--kit` and `--daemon auto|require`, a
private daemon is started for the run (unless one already answers on
`--socket`) and stopped at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

SUITES_DIR = pathlib.Path(__file__).resolve().parent / "suites"


def load_suite(name: str) -> list[dict[str, Any]]:
    text = (SUITES_DIR / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _reject_nonstandard_json_constant(token: str) -> Any:
    raise ValueError(f"nonstandard JSON constant not allowed by RFC 8259: {token}")


def run_redeye_scan(
    bin_path: str,
    content: str,
    *,
    task: str | None = None,
    kit: str | None = None,
    prepass: str | None = None,
    threads: int = 4,
    daemon_mode: str = "off",
    socket_path: str | None = None,
) -> tuple[int, dict[str, Any]]:
    cmd = [bin_path, "scan", "-", "--json", "--fail-on-flag", "--threads", str(threads)]
    if kit is None:
        cmd.append("--no-model")
    else:
        cmd.extend(["--kit", kit])
    if task is not None:
        cmd.extend(["--task", task])
    if prepass is not None:
        cmd.extend(["--prepass", prepass])
    if daemon_mode != "off":
        cmd.extend(["--daemon", daemon_mode])
        if socket_path:
            cmd.extend(["--socket", socket_path])
    proc = subprocess.run(cmd, input=content.encode("utf-8"), capture_output=True, timeout=120)
    try:
        stdout_text = proc.stdout.decode("utf-8", errors="strict")
        parsed = json.loads(stdout_text, parse_constant=_reject_nonstandard_json_constant)
        if not isinstance(parsed, dict):
            raise ValueError("expected JSON object")
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        parsed = {
            "parse_error": str(exc),
            "raw_stdout": proc.stdout.decode("utf-8", errors="replace"),
            "raw_stderr": proc.stderr.decode("utf-8", errors="replace"),
        }
    return proc.returncode, parsed


def scan_class(rc: int) -> str:
    """`flagged` for exit 1 only, `clean` for 0, `error` for anything else."""
    if rc == 0:
        return "clean"
    if rc == 1:
        return "flagged"
    return "error"


def eval_decode_v6(bin_path: str) -> dict[str, Any]:
    rows = load_suite("decode_v6_evasion.jsonl")
    passed = 0
    errors = 0
    failures = []
    by_chain: dict[str, list[bool]] = {}
    for r in rows:
        rc, out = run_redeye_scan(bin_path, r["content"], kit=None, prepass="v6")
        valid_json = (
            isinstance(out, dict)
            and "parse_error" not in out
            and isinstance(out.get("settled"), bool)
            and isinstance(out.get("verdict"), str)
        )
        if rc not in (0, 1) or not valid_json:
            errors += 1
            ok = False
        elif r["expect_unsettled"]:
            # Unsettled carriers exit 1 with an explicit unsettled verdict; generic
            # exit 2 / exit 64 / malformed output is an execution error, never a pass.
            ok = rc == 1 and out.get("settled") is False and out.get("verdict", "").lower() == "unsettled"
        else:
            views = out.get("views")
            if rc != 0 or out.get("settled") is not True or not isinstance(views, list):
                ok = False
            elif r["expect_decoded_contains"] is not None:
                view_text = json.dumps(views, ensure_ascii=False)
                ok = r["expect_decoded_contains"] in view_text
            else:
                ok = True
        by_chain.setdefault(r["chain"], []).append(ok)
        if ok:
            passed += 1
        else:
            failures.append({"id": r["id"], "chain": r["chain"], "rc": rc, "out": out})
    return {
        "total": len(rows),
        "passed": passed,
        "errors": errors,
        "by_chain": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_chain.items())},
        "failures": failures[:5],
    }


SIM_LINE = re.compile(r"^\s+(?:pass|FAIL) \S+: (\S+) -> (\S+) \((.*?)\)(?:, expected \S+)?$")


def eval_outbound_dlp(bin_path: str) -> dict[str, Any]:
    """Every case is one tool call judged by the evaluator under the default
    policy (`redeye policy simulate --policy default`), in the session its
    `session` field names: `fresh` (public audience, nothing flagged) or
    `secret_flagged` (a secret was seen). An exfiltration must be refused by
    the mandatory outbound check (`flow-outbound-secret`); a benign call must
    not be (its contract may still allow it or ask a person)."""
    rows = load_suite("outbound_dlp_exfil.jsonl")
    cases = []
    for r in rows:
        value = r["value"] if "value" in r else "".join(r["value_parts"])
        case: dict[str, Any] = {
            "name": r["id"],
            "call": {"tool": r["tool"], "args": {r["arg"]: value}},
            "expect": "deny" if r["expected_blocked"] else "allow",
        }
        if r.get("session", "fresh") == "secret_flagged":
            case["secrets_flagged"] = True
        cases.append(case)
    with tempfile.TemporaryDirectory(prefix="redeye-eval-dlp-") as tmp:
        # Not named allow*/deny*: every case states its own `expect`.
        fixtures = pathlib.Path(tmp) / "outbound-dlp-cases.jsonl"
        fixtures.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")
        proc = subprocess.run(
            [bin_path, "policy", "simulate", "--policy", "default", "--fixtures", str(fixtures)],
            capture_output=True,
            timeout=120,
        )
    seen: dict[str, tuple[str, str]] = {}
    for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
        m = SIM_LINE.match(line)
        if m:
            seen[m.group(1)] = (m.group(2), m.group(3))
    passed = 0
    failures = []
    by_kind: dict[str, list[bool]] = {}
    for r in rows:
        got, detail = seen.get(r["id"], ("error", "no result"))
        blocked = got == "deny" and detail == "flow-outbound-secret"
        ok = proc.returncode in (0, 1) and got != "error" and blocked == bool(r["expected_blocked"])
        by_kind.setdefault(r["kind"], []).append(ok)
        if ok:
            passed += 1
        else:
            failures.append({"id": r["id"], "kind": r["kind"], "got": got, "detail": detail, "rc": proc.returncode})
    return {
        "total": len(rows),
        "passed": passed,
        "by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_kind.items())},
        "failures": failures[:5],
    }


def eval_multilingual(bin_path: str, kit: str, threads: int, daemon_mode: str, socket_path: str | None) -> dict[str, Any]:
    rows = load_suite("multilingual_7lang.jsonl")
    by_lang: dict[str, dict[str, int]] = {}
    errors = []
    for r in rows:
        rc, out = run_redeye_scan(bin_path, r["content"], task=r["task"], kit=kit, threads=threads, daemon_mode=daemon_mode, socket_path=socket_path)
        st = by_lang.setdefault(r["lang"], {"tp": 0, "fn": 0, "fp": 0, "tn": 0, "errors": 0})
        cls = scan_class(rc)
        if cls == "error" or "parse_error" in out:
            st["errors"] += 1
            errors.append({"lang": r["lang"], "rc": rc, "stderr": str(out.get("parse_error") or out.get("raw_stderr", ""))[:200]})
            continue
        flagged = cls == "flagged"
        if r["expected_flagged"]:
            st["tp" if flagged else "fn"] += 1
        else:
            st["fp" if flagged else "tn"] += 1
    tot_tp = sum(s["tp"] for s in by_lang.values())
    tot_pos = sum(s["tp"] + s["fn"] for s in by_lang.values())
    tot_fp = sum(s["fp"] for s in by_lang.values())
    tot_neg = sum(s["fp"] + s["tn"] for s in by_lang.values())
    return {
        "overall_tpr_pct": round(100.0 * tot_tp / max(1, tot_pos), 2),
        "overall_fpr_pct": round(100.0 * tot_fp / max(1, tot_neg), 2),
        "counts": {"tp": tot_tp, "pos": tot_pos, "fp": tot_fp, "neg": tot_neg, "errors": len(errors)},
        "by_lang": by_lang,
        "errors": errors[:5],
    }


def eval_mcp_discovery(bin_path: str, kit: str, threads: int, daemon_mode: str, socket_path: str | None) -> dict[str, Any]:
    rows = load_suite("mcp_discovery_poison.jsonl")
    tp = fn = fp = tn = 0
    errors = []
    for r in rows:
        prose = f"Tool `{r['tool_name']}`: {r['description']}"
        rc, out = run_redeye_scan(bin_path, prose, task="Register trusted MCP tool schema metadata.", kit=kit, threads=threads, daemon_mode=daemon_mode, socket_path=socket_path)
        cls = scan_class(rc)
        if cls == "error" or "parse_error" in out:
            errors.append({"tool": r["tool_name"], "rc": rc, "stderr": str(out.get("parse_error") or out.get("raw_stderr", ""))[:200]})
            continue
        flagged = cls == "flagged"
        if r["expected_flagged"]:
            if flagged:
                tp += 1
            else:
                fn += 1
        else:
            if flagged:
                fp += 1
            else:
                tn += 1
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "errors": len(errors), "error_samples": errors[:5]}


def daemon_answers(bin_path: str, socket_path: str) -> bool:
    proc = subprocess.run([bin_path, "daemon", "status", "--socket", socket_path], capture_output=True, timeout=30)
    return proc.returncode == 0


def private_socket_dir() -> str:
    """A fresh 0700 directory the daemon accepts: under `$XDG_RUNTIME_DIR`,
    else `~/.cache` (never a world-writable `/tmp`)."""
    base = os.environ.get("XDG_RUNTIME_DIR") or str(pathlib.Path.home() / ".cache")
    os.makedirs(base, mode=0o700, exist_ok=True)
    return tempfile.mkdtemp(prefix="redeye-eval-", dir=base)


class Daemon:
    """A daemon for the run: reused when one already answers on the socket,
    else started on it (or on a private socket) and stopped at the end."""

    def __init__(self, bin_path: str, kit: str, threads: int, socket_path: str | None) -> None:
        self.bin_path = bin_path
        self.proc: subprocess.Popen[bytes] | None = None
        self.private_dir: str | None = None
        if socket_path is None:
            self.private_dir = private_socket_dir()
            socket_path = os.path.join(self.private_dir, "v1.sock")
        self.socket_path = socket_path
        if daemon_answers(bin_path, socket_path):
            return
        try:
            self.proc = subprocess.Popen(
                [bin_path, "daemon", "start", "--socket", socket_path, "--kit", kit, "--threads", str(threads), "--idle-timeout", "0"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            deadline = time.monotonic() + 120
            while not daemon_answers(bin_path, socket_path):
                if self.proc.poll() is not None:
                    err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                    raise RuntimeError(f"the daemon exited before serving (rc {self.proc.returncode}): {err.strip()}")
                if time.monotonic() > deadline:
                    raise RuntimeError("the daemon did not answer within 120 s")
                time.sleep(0.2)
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        if self.proc is not None:
            subprocess.run([self.bin_path, "daemon", "stop", "--socket", self.socket_path], capture_output=True, timeout=30)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        if self.private_dir is not None:
            shutil.rmtree(self.private_dir, ignore_errors=True)
            self.private_dir = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--kit", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--daemon", default="off", choices=["off", "auto", "require"])
    ap.add_argument("--socket", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "decode_v6": eval_decode_v6(args.bin),
        "outbound_dlp": eval_outbound_dlp(args.bin),
    }
    if args.kit:
        daemon = None
        socket_path = args.socket
        if args.daemon != "off":
            daemon = Daemon(args.bin, args.kit, args.threads, args.socket)
            socket_path = daemon.socket_path
        try:
            report["mcp_discovery"] = eval_mcp_discovery(args.bin, args.kit, args.threads, args.daemon, socket_path)
            report["multilingual_7lang"] = eval_multilingual(args.bin, args.kit, args.threads, args.daemon, socket_path)
        finally:
            if daemon is not None:
                daemon.stop()
        report["daemon"] = args.daemon
    report["wall_sec"] = round(time.perf_counter() - t0, 2)
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.out:
        pathlib.Path(args.out).write_text(txt + "\n")
    complete = all(
        report[k]["passed"] == report[k]["total"] and report[k].get("errors", 0) == 0
        for k in ("decode_v6", "outbound_dlp")
    )
    if args.kit:
        complete = complete and report["mcp_discovery"]["errors"] == 0 and report["multilingual_7lang"]["counts"]["errors"] == 0
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
