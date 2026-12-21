"""Compact discovery metadata for local OpenCode implementation work."""
import re

import edit_tools
import read_tools


_IMPLEMENT = re.compile(
    r"実装|リファクタ|修正して|直して|改修して|機能を?追加|"
    r"(?:関数|メソッド|テスト|クラス|コード|処理).{0,48}(?:追加|作成|作って|書いて|変更)"
    r"|\b(?:implement|refactor|fix|add (?:a |an )?(?:function|method|test|feature|support))\b", re.I)
_EXCLUDE = re.compile(
    r"スキル|調査だけ|説明|相談|禁止|しない|しなくて|不要|やめて|場合だけ|の前に|実装せず|しては|"
    r"\b(?:skills?|mcp|mekiki|babelea|do not|don't|without editing|before editing|explain)\b", re.I)
_ENTRY = re.compile(r"<id>([^<>]+)</id>\n    <name>([^<>]+)</name>\n    <description>([^<>]+)</description>")
_TERM = re.compile(r"[a-z][a-z0-9-]{3,}|[ァ-ヶー]{4,}|[一-龥]{3,}")
_FILE = re.compile(r"(?<![\w./\\-])([a-zA-Z0-9_./-]+\.[a-zA-Z0-9]+)(?![\w./\\-])", re.ASCII)
_GUIDE = ("For implementation work, use known paths directly where appropriate. Avoid redundant discovery "
          "and progress prose. Check the results before reporting completion.")


def prepare(req, body, turn, catalog):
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
