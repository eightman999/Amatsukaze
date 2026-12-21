"""Request-local Babelea claim checks. Never give the engine a persistent workspace."""
import json
import os
import re
import subprocess
import tempfile


MAX_OUTPUT = 256 * 1024


def check_binary(path):
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or not os.access(path, os.X_OK) or path.stat().st_mode & 0o022):
        raise ValueError("invalid evidence verifier")
    return path


def verify(engine, draft, output):
    """Check literal identifiers, numbers and units in a tool-grounded draft.

    Pass only the reply and its current evidence through stdin. Do not use
    engine-generated replacement text, grant tool access, or promote claims.
    """
    parts = (output,) if isinstance(output, str) else output
    if (not parts or any(not item.strip() for item in parts)
            or sum(len(item.encode()) for item in parts) > MAX_OUTPUT or len(draft.encode()) > 64 * 1024):
        return "unavailable"
    payload = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(
        name="verify_claims", arguments=dict(draft=draft, prune_only=True,
            spans=[{"span_num": i, "text": item, "trust": "L1"}
                   for i, item in enumerate(parts, 1)])))
    try:
        with tempfile.TemporaryDirectory(prefix="mio-proof-") as root:
            response = subprocess.run(
                [str(engine), "--root", root, "mcp"], cwd=root, check=True, timeout=3,
                env={"HOME": root, "PATH": "/usr/bin:/bin", "TMPDIR": root},
                input=(json.dumps(payload, ensure_ascii=False) + "\n").encode(),
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        msg = json.loads(response.stdout)
        result = msg["result"]
        if type(msg["id"]) is not int or msg["id"] != 1 or result["isError"] is not False:
            return "unavailable"
        report = result["structuredContent"]
        if report["clean"] is False:
            return "conflict"
        if (report["clean"] is True and type(report["preserved_count"]) is int
                and report["preserved_count"] > 0):
            return "checked"
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, RecursionError):
        pass
    return "unavailable"


def oss_summary(output, target, loads):
    """Return a candidate and its source fields. Never vote over tool-supplied prose."""
    invalid = ("", "")
    try:
        report = loads(output)
        if report["target"] != target["package"] or report["ecosystem"] != target["ecosystem"]:
            return invalid
        verdict, action = report["status"], report["recommended_action"]
        flags, checks = report["risk_flags"], report["checks"]
        if not isinstance(flags, list) or not isinstance(checks, list) or not checks:
            return invalid
        if any(not isinstance(f, str) or not re.fullmatch(r"[a-z][a-z0-9_]{1,48}", f) for f in flags):
            return invalid
        statuses = [item["status"] for item in checks]
        if any(s not in ("Pass", "Warn", "Fail") for s in statuses):
            return invalid
        highest = "Fail" if "Fail" in statuses else "Warn" if "Warn" in statuses else "Pass"
        if verdict != highest:
            return invalid
    except (ValueError, KeyError, TypeError, RecursionError):
        return invalid
    if verdict == "Pass" and action == "install" and not flags:
        detail = "検証を通過しました。"
    elif verdict == "Warn" and action == "review_warnings":
        detail = "警告の内容を確認してください。"
    elif verdict == "Fail" and action in ("do_not_install", "block"):
        detail = "導入を見送ってください。"
    else:
        return invalid
    if flags:
        detail += " 警告項目 " + "、".join(flags[:4])
    source = {k: report[k] for k in ("target", "ecosystem", "status", "recommended_action", "risk_flags")}
    summary = f'Mekiki · {target["ecosystem"]}/{target["package"]} · {verdict}（{action}）。{detail}'
    return summary, json.dumps(source, ensure_ascii=False)
