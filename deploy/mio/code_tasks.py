"""Compact discovery metadata for local OpenCode implementation work."""
import re

import edit_tools
import evidence
import multi_tools
import read_tools


_IMPLEMENT = re.compile(
    r"実装|リファクタ|修正して|(?<!言い)(?<!いい)(?<!書き)(?<!見)直して|改修して|機能を?追加|"
    r"(?:関数|メソッド|テスト|クラス|コード|処理).{0,48}(?:追加|作成|作って|書いて|変更)"
    r"|\b(?:implement|refactor|fix|add (?:a |an )?(?:function|method|test|feature|support))\b", re.I)
_EXCLUDE = re.compile(
    r"スキル|調査だけ|説明|(?:前|直前|先ほど|今)の(?:回答|返答|発言)|相談|禁止|しない|しなくて|不要|やめて|場合だけ|の前に|実装せず|しては|"
    r"\b(?:skills?|mcp|mekiki|babelea|do not|don't|without editing|before editing|explain)\b", re.I)
_ENTRY = re.compile(r"<id>([^<>]+)</id>\n    <name>([^<>]+)</name>\n    <description>([^<>]+)</description>")
_TERM = re.compile(r"[a-z][a-z0-9-]{3,}|[ァ-ヶー]{4,}|[一-龥]{3,}")
_FILE = re.compile(r"(?<![\w./\\-])([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)(?![\w./\\-])", re.ASCII)
_GUIDE = ("For implementation work, use known paths directly where appropriate. Avoid redundant discovery "
          "and progress prose. Check the results before reporting completion.")

# A read-only batch completes a read request, but here it starts implementation.
PREFIX = "call_mio_code_"
_MULTI = re.compile(r"複数(?:の)?(?:ファイル|モジュール)|またがる|またいで|横断|"
                    r"\b(?:multi[- ]file|across (?:multiple )?(?:files|modules))\b", re.I)
_DISCOVERY = (" For work across files, locate the relevant paths first. Group independent, permitted "
              "reads in one turn when possible. Respect dependencies and requested ordering.")
_TARGET = re.compile(r"(?P<quote>\x60?)" + _FILE.pattern + r"(?P=quote)", re.ASCII)
_SEPARATOR = re.compile(r" *(?:と|、|，|および|及び|,(?: *and)?) *| +and +", re.I)
_ENGLISH = re.compile(r" *(?:please +)?(?:fix|refactor|(?:implement|fix|refactor) [^:;?!]{1,180} (?:in|across)) +", re.I)
_ORDERED = re.compile(
    r"読ま|読むな|見ない|開か|触ら|せずに|するな|したら|もし|場合|先に|まず|条件|新規|作成|[?？]|"
    r"以外|除外|だけ|のみ|順番|順に|してから|前に|後で|後に|許可|削除|ではなく|片方|一方|どちら|"
    r"\b(?:before|after|first|only|except|unless|if|then|instead|skip|ignore|without|create|delete|not|or)\b", re.I)


def prepare(req, body, turn, catalog, *, multi_file=False):
    """Use only the latest user request for routing, including after a tool return."""
    rows = body["messages"]
    question = turn.question
    names = {t["function"]["name"] for t in body["tools"]}
    if (len(question) > 4096 or not _IMPLEMENT.search(question) or _EXCLUDE.search(question)
            or body.get("tool_choice") != "auto"
            or "read" not in names or not names.intersection({"edit", "write"})
            or turn.mode != ("off" if rows[-1]["role"] == "tool" else "direct")):
        return None
    user = next(m for m in reversed(req["messages"]) if m["role"] == "user")
    current = next(m for m in reversed(rows) if m["role"] == "user")
    if user.get("content") != question or current["content"] != question:
        return None

    # The full tool schemas and all loaded instructions stay intact. Keep
    # the index independent of the task so the next workspace can reuse it.
    entries = _ENTRY.findall(catalog[0])
    if not entries or len({key for key, _, _ in entries}) != len(entries):
        return None
    lower = question.lower()
    terms = set(_TERM.findall(lower))
    index, details = [], []
    for key, name, description in entries:
        if (not re.fullmatch(r"[\w.:-]{1,100}", key) or not re.fullmatch(r"[\w.:-]{1,100}", name)
                or key.lower() in lower or name.lower() in lower):
            return None
        index.append(key if key == name else f"{key} ({name})")
        if not terms.isdisjoint(_TERM.findall(description.lower())):
            details.append(f"{key}: {description}")
    listing = "<available_skills>\n" + ", ".join(index) + "\n</available_skills>"
    extra = "\n\n" + _GUIDE
    if (multi_file and body.get("parallel_tool_calls", True) is True and _MULTI.search(question)
            and not _FILE.search(question) and not _ORDERED.search(question)):
        extra += _DISCOVERY
    if details:
        extra += "\nMatching skill descriptions:\n" + "\n".join(details)
    if len(listing) + len(extra) >= len(catalog[0]):
        return None
    prefix = rows[0]["content"]
    return dict(body, messages=[
        dict(rows[0], content=prefix[:catalog.start()] + listing + prefix[catalog.end():]),
        dict(rows[1], content=rows[1]["content"] + extra), *rows[2:]])


def initial_read(body):
    """A single explicit relative path may be offered to Muse once. Never infer a write."""
    rows = body["messages"]
    if len(rows) != 3 or rows[-1]["role"] != "user":
        return None
    query = rows[-1]["content"]
    if (not query.isprintable() or len(query) > 800
            or not re.search(r"実装して|修正して|直して|改修して|リファクタして", query)
            or re.search(r"読ま|見ない|開か|触ら|せずに|するな|したら|もし|場合|先に|まず|条件|新規|作成|[?？]", query)):
        return None
    files = _FILE.findall(query)
    if len(files) != 1 or not edit_tools.safe_path(files[0]):
        return None
    path = files[0]
    if not re.match(r"^(\x60?)" + re.escape(path) + r"\1 *(?:の|を|に)", query):
        return None
    proposal = read_tools.Proposal("read", {"path": path})
    return proposal if read_tools.supported(body, proposal) else None


def _targets(query):
    """A contiguous list of explicit, independent source paths. Do not mine examples or logs."""
    if (not query.isprintable() or len(query) > 1200 or not _IMPLEMENT.search(query)
            or _ORDERED.search(query) or _EXCLUDE.search(query)):
        return ()
    if query.endswith("."):
        query = query[:-1]
    matches = list(_TARGET.finditer(query))
    if not 2 <= len(matches) <= multi_tools.LIMIT:
        return ()
    if any(not _SEPARATOR.fullmatch(query[a.end():b.start()]) for a, b in zip(matches, matches[1:])):
        return ()
    head, rest = query[:matches[0].start()], query[matches[-1].end():]
    if _ENGLISH.fullmatch(head):
        if not re.match(r"(?:$|[ .,])", rest):
            return ()
    elif (not re.fullmatch(r" *(?:対象(?:ファイル)?(?:は|[:：]))? *", head)
          or not re.match(r" *(?:の|を|に|で)", rest) or re.match(r" *を *(?:除|変更せず|編集せず)", rest)
          or not re.search(r"実装して|修正して|直して|改修して|リファクタして", rest)):
        return ()
    paths = tuple(match[2] for match in matches)
    if (len(set(paths)) != len(paths) or not all(map(edit_tools.safe_path, paths))
            or any(path.rsplit(".", 1)[1].isdigit() for path in paths)):
        return ()
    return paths


def initial_batch(body):
    """Keep full tool availability for the implementation after these reads."""
    rows = body["messages"]
    if (len(rows) != 3 or rows[-1]["role"] != "user" or body.get("parallel_tool_calls", True) is not True
            or body.get("tool_choice") != "auto"):
        return None
    paths = _targets(rows[-1]["content"])
    items = tuple(read_tools.Proposal("read", {"path": path}) for path in paths)
    if items and all(read_tools.supported(body, p) for p in items):
        return multi_tools.Batch(items, prefix=PREFIX)
    return None


def valid_start(body, loads):
    """Check the first read set on every continuation. Keep failures out of code generation."""
    rows = body["messages"]
    pos = max(i for i, row in enumerate(rows) if row["role"] == "user")
    tail = rows[pos+1:]
    marked = [call for row in tail for call in row.get("tool_calls", []) if call["id"].startswith(PREFIX)]
    if not marked:
        return True
    batch = initial_batch(dict(body, messages=rows[:pos+1]))
    if not batch or len(marked) != len(batch.items):
        return False
    # Validate the numbered read envelope, not error words in the program.
    # Source may legitimately contain e.g. a variable named "truncated".
    results = multi_tools.match_results(tail[:len(marked)+1], batch.items, set(), loads, prefix=PREFIX)
    return bool(results and sum(len(value.encode()) for value in results) <= evidence.MAX_OUTPUT
                and all(edit_tools.read_lines(item.arguments["path"], value) is not None
                        for item, value in zip(batch.items, results)))
