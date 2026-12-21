"""OpenCode-only, explicit replacement and check plans. Never run a command here."""
from dataclasses import dataclass
import re

import evidence
import read_tools as rt
from multi_tools import Batch


PREFIX = "call_mio_task_"
_PATH = r"(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*/){0,8}[a-zA-Z0-9_][a-zA-Z0-9_.-]*[.][a-zA-Z0-9]+"
# Literal arguments only. No string unescaping, interpolation, inferred file
# locations or construction of commands from model text or tool output.
_FILE = r"(?:`" + _PATH + r"`|" + _PATH + r")"
_LITERAL = r"(?:`[^`\r\n]{1,240}`|「[^「」\r\n]{1,240}」)"
_READ = re.compile(r"(?:read(?:ツール)?で *)?(?P<files>" + _FILE + r"(?: *と *" + _FILE +
                   r"){0,2}) *を(?:読んで|読み|確認して|開いて) *[、，,]? *")
_CHANGE = re.compile(r"(?:(?P<file>" + _FILE + r") *の *)?(?P<old>" + _LITERAL +
                     r") *を *(?P<new>" + _LITERAL + r") *に(?:置換|変更|修正|書き換え|差し替え|変え)")
_RUN = re.compile(r"(?:shell(?:ツール)?で *)?(?P<command>" + _LITERAL +
                  r") *を(?:実行|走らせ)")
_REPORT = re.compile(r"(?:して|し|て|る)? *[、，,。]? *(?:(?:その)?(?:テスト|実行|確認|検証)?結果を"
                     r"(?:簡潔に|短く)?(?:教えて|報告して|まとめて|返して))?" + rt._END)
_THEN = re.compile(r"(?:してから|して|し|て) *[、，,。]? *(?:その後 *[、，,]? *)?")
_CHECKS = {
    "git diff --check": "diff", "cargo check": "cargo", "cargo check --locked": "cargo",
    "cargo test": "rust", "cargo test --locked": "rust", "go test ./...": "go",
    "pytest -q": "pytest", "python3 -m pytest -q": "pytest",
    "python -m pytest -q": "pytest",
}
for python in ("python", "python3"):
    for flags in ("", " -q", " discover", " discover -q"):
        _CHECKS[python + " -m unittest" + flags] = "unittest"


@dataclass(frozen=True)
class Step:
    items: tuple[rt.Proposal, ...]
    plan_tools: frozenset[str] = frozenset()

    def ballot(self, body):
        if len(self.items) > 1:
            return Batch(self.items).ballot(body)
        return self.items[0].ballot(body)

    def calls(self):
        return [p.call(prefix=PREFIX) for p in self.items]


@dataclass(frozen=True)
class Report:
    text: str
    outputs: tuple[str, ...] = ()
    verified: bool = False


def check_kind(command):
    if command in _CHECKS:
        return _CHECKS[command]
    if re.fullmatch(r"(?:python3? -m py_compile|node --check) " + _PATH, command):
        path = command.split()[-1]
        if safe_path(path) and path.endswith((".py", ".js", ".mjs", ".cjs")):
            return "syntax"
    return None


def safe_path(path):
    return (len(path) <= 240 and re.fullmatch(_PATH, path) and not rt._SENSITIVE.search(path)
            and not re.search(r"(?:^|/)(?:node_modules|vendor|secrets?|credentials)(?:[./]|$)",path,re.I)
            and all(not part.endswith(".") for part in path.split("/")))


def parse(query, body):
    """Return the entire sequence only if all requested operations are understood."""
    if (body.get("tool_choice") != "auto" or not isinstance(query, str) or len(query) > 1400
            or not query.isprintable()):
        return None
    steps = []
    paths = []
    if read := _READ.match(query):
        paths = [p.strip("`") for p in re.split(" *と *", read["files"])]
        if len(set(paths)) != len(paths) or not all(map(safe_path, paths)):
            return None
        query = query[read.end():]
    if change := _CHANGE.match(query):
        path = (change["file"] or "").strip("`") or (paths[0] if len(paths) == 1 else "")
        if not safe_path(path) or (paths and path not in paths):
            return None
        old, new = change["old"][1:-1], change["new"][1:-1]
        if not old.strip() or not new.strip() or old == new:
            return None
        steps.append(Step(tuple(rt.Proposal("read", {"path":p}) for p in paths or [path])))
        steps.append(Step((rt.Proposal("edit", dict(path=path, oldString=old, newString=new)),)))
        steps.append(Step((rt.Proposal("read", {"path":path}),)))
        query = query[change.end():]
        if sep := _THEN.match(query):
            if _RUN.match(query[sep.end():]):
                query = query[sep.end():]
    elif paths:
        return None
    commands = set()
    for _ in range(2):
        run = _RUN.match(query)
        if not run:
            break
        command = run["command"][1:-1]
        if command in commands or not check_kind(command):
            return None
        commands.add(command)
        steps.append(Step((rt.Proposal("shell", {"command":command}),)))
        query = query[run.end():]
        sep = _THEN.match(query)
        if not sep or not _RUN.match(query[sep.end():]):
            break
        query = query[sep.end():]
    if (not steps or not _REPORT.fullmatch(query)
            or not all(rt.supported(body, p) for s in steps for p in s.items)):
        return None
    return steps


def read_lines(path, output):
    """Accept numbered OpenCode reads only. Never edit a path supplied by the result."""
    header, _, rest = output.partition("\n")
    prefix = f"Read file {path}, lines 1-"
    if not header.startswith(prefix) or not header[len(prefix):].isdigit():
        return None
    rows = rest.splitlines()
    if not rows or str(len(rows)) != header[len(prefix):]:
        return None
    lines = []
    for i, row in enumerate(rows, 1):
        number = f"{i}: "
        if not row.startswith(number):
            return None
        lines.append(row[len(number):])
    return "\n".join(lines)


@dataclass(frozen=True)
class Check:
    text: str
    passed: bool


def checked_result(command, output):
    """Allow only positive completion markers, not arbitrary successful-looking prose."""
    kind = check_kind(command)
    text = output.strip()
    status = re.search(r"(?:^|\n)Exit code: (-?[0-9]+)$", text)
    if status and status[1] != "0":
        return Check(f"コマンドは失敗しました（終了コード {status[1]}）。", False)
    if re.search(r"(?im)^\s*(?:error\b|failed\b|failure\b|aborted\b|cancelled\b|denied\b|"
                 r"permission denied|エラー|失敗)|truncated|timed out|切り捨て|Exit code:", text):
        return None
    if kind in ("diff", "syntax") and text == "(no output, exit code 0)":
        return Check("コマンドは正常に終了しました（出力なし）。", True)
    if kind == "unittest" and (ran := re.search(
            r"(?:^|\n)(Ran [1-9][0-9]* tests?) in [0-9.]+s\n\nOK(?:\n|$)", text)):
        return Check(f"テスト成功（{ran[1]}, OK）。", True)
    if kind == "pytest" and re.search(r"(?:^|\n)[1-9][0-9]* passed in [0-9.]+s$", text):
        return Check("テストは成功しました。", True)
    if kind == "rust" and re.search(r"(?m)^test result: ok[.] [1-9][0-9]* passed; 0 failed;", text):
        return Check("テストは成功しました。", True)
    if kind == "go" and re.search(r"(?m)^ok\s+", text) and not re.search(r"(?m)^FAIL\b", text):
        return Check("テストは成功しました。", True)
    if kind == "cargo" and re.search(r"(?m)^\s*Finished .+ profile .+ in .+$", text):
        return Check("cargo check が完了しました。", True)
    return None


STOP = Report("処理結果を確認できませんでした。追加の編集やコマンド実行は保留しました。")


def advance(req, body, turn, loads):
    """Rebuild the current turn, checking prior invocations before each new vote."""
    rows = body["messages"]
    pos = max(i for i, row in enumerate(rows) if row["role"] == "user")
    tail = rows[pos+1:]
    if tail and not any(c["id"].startswith(PREFIX) for r in tail for c in r.get("tool_calls", [])):
        return None
    if (not tail and (turn.mode != "direct" or req["messages"][-1].get("content") != turn.question)):
        return None
    steps = parse(turn.question, body) if rows[pos]["content"] == turn.question else None
    if not steps or (not req.get("parallel_tool_calls", True) and len(steps[0].items) > 1):
        return STOP if tail else None
    seen, outputs = set(), []
    expected, summary = None, ""
    total = 0
    for index, step in enumerate(steps):
        if not tail:
            # The selector needs the same schemas across the entire validated
            # plan, including earlier calls and checks still to come.
            names = frozenset(item.name for part in steps for item in part.items)
            return Step(step.items, names)
        calls = tail[0].get("tool_calls", [])
        n = len(step.items)
        if tail[0]["role"] != "assistant" or len(calls) != n or len(tail) < n+1:
            return STOP
        results = {r["tool_call_id"]:r["content"] for r in tail[1:n+1] if r["role"] == "tool"}
        if len(results) != n:
            return STOP
        for call, item in zip(calls, step.items):
            key, f, args = call["id"], call["function"], item.arguments
            if (key in seen or not key.startswith(PREFIX) or key not in results
                    or item.name != f["name"] or args != loads(f["arguments"])):
                return STOP
            seen.add(key)
            out = results[key]
            total += len(out.encode())
            if not out.strip() or total > evidence.MAX_OUTPUT:
                return STOP
            outputs.append(out)
            if item.name == "read":
                text = read_lines(args["path"], out)
                if text is None:
                    return STOP
                if index == 0:
                    edit = steps[1].items[0].arguments
                    if args["path"] == edit["path"]:
                        old = edit["oldString"]
                        if old not in text or text.find(old) != text.rfind(old):
                            return Report("置換元が一意に見つからないため、編集と実行を保留しました。")
                        expected = text.replace(old, edit["newString"], 1)
                elif text != expected:
                    return Report("編集後の内容が指定の置換と一致しません。追加の実行を保留しました。")
                else:
                    summary = f'{args["path"]} を編集し、内容を再確認しました。'
            elif item.name == "edit":
                if out.strip() != f'Edited {args["path"]} (1 replacement)':
                    return Report("編集の完了を確認できません。追加の実行を保留しました。")
            else:
                result = checked_result(args["command"], out)
                if not result:
                    return Report("コマンドの成否を確認できません。実行結果を確認してください。")
                summary += result.text
                if not result.passed:
                    if len(tail) != n+1:
                        return STOP
                    if index != len(steps)-1:
                        summary += "後続のコマンドは保留しました。"
                    return Report(summary, tuple(outputs), True)
        tail = tail[n+1:]
    if tail or not summary:
        return STOP
    return Report(summary, tuple(outputs), True)
