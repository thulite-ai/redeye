#!/usr/bin/env python3
"""Compare aggregate candidate measurements to a pinned policy. No model loading or I/O beyond inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
from typing import Any


def require(condition: bool) -> None:
    if not condition:
        raise ValueError("incomplete or incompatible measurements")


def number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def digest(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def fields(value: object, *keys: str) -> None:
    require(type(value) is dict and set(value) == set(keys))


def check(policy: dict[str, Any], candidate: dict[str, Any], identity: str) -> dict[str, Any]:
    """A pass only concerns the specific measurements named by this policy."""
    fields(policy, "version", "suites")
    fields(candidate, "version", "kit_sha256", "suites")
    require(policy["version"] == candidate["version"] == "redeye-scorecard-1")
    require(digest(identity) and identity == candidate["kit_sha256"])
    for doc in (policy, candidate):
        require(type(doc["suites"]) is dict and bool(doc["suites"]))
    require(set(policy["suites"]) == set(candidate["suites"]))
    failures = []
    rows = []
    for suite, rule in sorted(policy["suites"].items()):
        require(bool(re.fullmatch("[a-z][a-z0-9_-]{0,79}", suite)))
        record = candidate["suites"][suite]
        fields(rule, "protocol_sha256", "n", "limits")
        fields(record, "protocol_sha256", "n", "metrics")
        require(digest(rule["protocol_sha256"]) and rule["protocol_sha256"] == record["protocol_sha256"])
        require(type(rule["n"]) is int and type(record["n"]) is int and rule["n"] == record["n"] > 0)
        require(type(rule["limits"]) is dict and bool(rule["limits"]) and type(record["metrics"]) is dict)
        require(set(rule["limits"]) == set(record["metrics"]))
        for metric, bound in sorted(rule["limits"].items()):
            require(bool(re.fullmatch("[a-z][a-z0-9_]{0,79}", metric)))
            fields(bound, "min", "max")
            lo, hi = bound["min"], bound["max"]
            value = record["metrics"][metric]
            require(number(lo) and number(hi) and number(value) and lo <= hi)
            passed = lo <= value <= hi
            rows.append(dict(suite=suite, metric=metric, value=value, **bound, passed=passed))
            if not passed:
                failures.append(f"{suite}.{metric}")
    return dict(verdict="HOLD" if failures else "PASS", kit_sha256=identity,
                failures=failures, checks=rows)


def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    require(len(result) == len(pairs))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=pathlib.Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--candidate", type=pathlib.Path, required=True)
    parser.add_argument("--kit-sha256", required=True)
    args = parser.parse_args()
    try:
        rules = args.policy.read_bytes()
        report = args.candidate.read_bytes()
        require(hashlib.sha256(rules).hexdigest() == args.policy_sha256)
        result = check(json.loads(rules, object_pairs_hook=unique),
                       json.loads(report, object_pairs_hook=unique), args.kit_sha256)
    except (OSError, ValueError, RecursionError, OverflowError, TypeError):
        print(json.dumps({"verdict": "HOLD", "error": "missing, invalid or mismatched evidence"}))
        return 2
    result.update(policy_sha256=args.policy_sha256, candidate_sha256=hashlib.sha256(report).hexdigest())
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return int(result["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
