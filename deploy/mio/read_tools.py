"""Bounded OpenCode read proposals and shared schema validation. No file or process access."""
import json
import re
import uuid
from dataclasses import dataclass

# Full-string matches only. Avoid treating pasted text, conditions, multiple
# locations or a path in a tool result as a request. Preserve exact literals.
_PATH = r"(?P<path>[A-Za-z0-9_./+@ぁ-んァ-ヶ一-龥ー-]{1,384})"
_END = r"(?:ください|下さい|ほしい|ね)?[。！!]?"
_RESULT = (r"(?:[、。 ]*(?:ファイルの中にある|ファイルの中の|ヒットした行の|該当する)?"
           r"(?:内容|中身|値|識別子|結果|行|ファイル名|パス|一覧|全文)(?:だけ|のみ)?(?:を)?"
           r"(?:そのまま)?(?:教えて|答えて|返して|表示して|出して|見せて))?")
_ONCE = r"(?:必ず)?(?:一度|一回|1回)?"
_PATTERN = r"(?P<pattern>[A-Za-z0-9_.*?ぁ-んァ-ヶ一-龥ー-]{1,96})"
_READ = re.compile(r"read *(?:ツール)?で *" + _PATH +
                   r" *を" + _ONCE + r"(?:読み取って|読み取り|読んで|読み|開いて|開き)" + _RESULT + _END)
_SEARCH = re.compile(r"(?P<name>glob|grep) *(?:ツール)?で *" + _PATH +
                     r" *から「" + _PATTERN + r"」を" + _ONCE + r"(?:検索して|検索し|探して)" + _RESULT + _END)
_LOCAL = re.compile(r"必ずreadツールを呼び出して、作業ディレクトリの *" + _PATH +
                    r" *の内容を読んでください。(?:回答はファイルの中の識別子だけにしてください。)?")
_SIMPLE = re.compile(r"read +" + _PATH)
_SENSITIVE = re.compile(r"(?:^|/)(?:id_(?:rsa|ed25519)|credentials|secrets?|auth[.]json|"
                        r"[^/]*[.](?:key|pem|p12|pfx|kdbx|env))(?:/|$)", re.I)


@dataclass(frozen=True)
class Proposal:
    name: str
    arguments: dict

    def ballot(self, body):
        # Only the private selection request sees the proposal. Keep all
        # original instructions and tool schemas, including the long prefix.
        messages = body["messages"]
        msg = messages[-1]
        description = json.dumps({"name": self.name, "arguments": self.arguments},
                                 ensure_ascii=False, separators=(",", ":"))
        prompt = ("候補 " + description +
                  "\nこの依頼と指示に従ってこのツールをこの引数で一度だけ要求するなら1。"
                  "不一致・禁止・不明・その他の応答なら0。数字1文字で選択。")
        if msg["role"] == "tool":
            return dict(body, messages=messages + [{"role":"user", "content":prompt}])
        return dict(body, messages=messages[:-1] + [dict(msg, content=msg["content"] + "\n" + prompt)])

    def calls(self):
        return [self.call()]

    def call(self, *, prefix="call_mio_"):
        return {"id": prefix + uuid.uuid4().hex, "type": "function",
                "function": {"name": self.name, "arguments": json.dumps(
                    self.arguments, ensure_ascii=False, separators=(",", ":"))}}


def supported(body, proposal):
    """Accept only the flat string fields of a compatible advertised schema."""
    for tool in body.get("tools", ()):
        f = tool["function"]
        if f.get("name") != proposal.name:
            continue
        schema = f.get("parameters")
        if (not isinstance(schema, dict) or schema.get("type") != "object"
                or set(schema) - {"type", "properties", "required", "additionalProperties", "description"}):
            return False
        required = schema.get("required")
        props = schema.get("properties")
        fields = {"read": {"path"}, "glob": {"pattern"}, "grep": {"pattern"}, "execute": {"code"},
                  "edit": {"path", "oldString", "newString"}, "shell": {"command"}}
        if (not isinstance(props, dict) or not isinstance(required, list)
                or any(not isinstance(k, str) or k not in proposal.arguments for k in required)
                or proposal.name not in fields or not fields[proposal.name].issubset(required)):
            return False
        for k, value in proposal.arguments.items():
            field = props.get(k)
            if (not isinstance(field, dict) or field.get("type") != "string"
                    or set(field) - {"type", "description", "minLength", "maxLength"}):
                return False
            lo, hi = field.get("minLength", 0), field.get("maxLength", 4096)
            if type(lo) is not int or type(hi) is not int or not 0 <= lo <= len(value) <= hi:
                return False
        return True
    return False


def match(query, body):
    if not isinstance(query, str) or len(query) > 600 or body.get("tool_choice") != "auto":
        return None
    found = (_READ.fullmatch(query) or _SEARCH.fullmatch(query)
             or _SIMPLE.fullmatch(query) or _LOCAL.fullmatch(query))
    if not found:
        return None
    fields = found.groupdict()
    name = fields.get("name", "read")
    path, pattern = fields["path"], fields.get("pattern")
    if found.re is _LOCAL and "/" in path:
        return None
    if found.re is _SIMPLE and "/" not in path and not re.fullmatch(r"[A-Za-z0-9_+-]+[.][A-Za-z0-9_-]+", path):
        return None
    parts = path.removeprefix("/").split("/")
    if ("を" in path or "から" in path or re.search(r"と.+[.].+", path) or "しない" in path or any(not p or p.startswith((".", "-")) for p in parts)
            or _SENSITIVE.search(path) or path.startswith(("/proc/", "/dev/", "/sys/"))):
        return None
    args = {"path": path}
    if name != "read":
        if not pattern or pattern.startswith(("-", ".")) or not any(c.isalnum() for c in pattern):
            return None
        if name == "grep" and any(c in pattern for c in ".*?"):
            return None
        if name == "glob" and pattern.count("*") + pattern.count("?") > 2:
            return None
        args["pattern"] = pattern
    proposal = Proposal(name, args)
    return proposal if supported(body, proposal) else None


def first_request(req, body, mode):
    last = req["messages"][-1]
    if mode != "direct" or last["role"] != "user" or last.get("content") != body["messages"][-1]["content"]:
        return None
    return match(last["content"], body)


def completed(query, body, loads):
    """Only skip tool selection after an exact one-call, one-result exchange."""
    messages = body["messages"]
    if len(messages) < 3 or messages[-1]["role"] != "tool" or messages[-3]["role"] != "user":
        return False
    calls = messages[-2].get("tool_calls", [])
    if (messages[-3]["content"] != query or len(calls) != 1
            or not calls[0]["id"].startswith("call_mio_")):
        return False
    result = messages[-1]
    if result["tool_call_id"] != calls[0]["id"] or not result["content"].strip() or re.search(
            r"(?i)^\s*(?:error\b|failed\b|エラー|失敗)|truncated|切り捨て", result["content"]):
        return False
    proposal = match(query, body)
    f = calls[0]["function"]
    return bool(proposal and proposal.name == f["name"] and proposal.arguments == loads(f["arguments"]))


# OpenCode 2 exposes MCP servers through a confined Code Mode catalog. The
# only two programs we may propose are a literal lookup and one typed call.
_LOOKUP = 'return search({namespace:"mekiki"})'
_PUBLIC = re.compile(
    r"(?i:mekiki) *で *(?:公開パッケージ|公開OSS) *(?P<ecosystem>crates|npm|pypi|rubygems)"
    r"[:：](?P<package>[a-z][a-z0-9_-]{0,63}) *を検証して" + _END)


def _verify_code(match):
    params = dict(match.groupdict(), privacy="strict")
    return "return await tools.mekiki.oss_verify(" + json.dumps(params, separators=(",", ":")) + ")"


def _has_verify(output, ecosystem, loads):
    try:
        items = loads(output)["items"]
    except (ValueError, KeyError, TypeError, RecursionError):
        return False
    if not isinstance(items, list):
        return False
    entries = [item for item in items if isinstance(item, dict)
               and item.get("path") == "tools.mekiki.oss_verify"]
    if len(entries) != 1:
        return False
    sig = entries[0].get("signature")
    return bool(isinstance(sig, str) and sig.startswith("tools.mekiki.oss_verify({")
            and "package?: string" in sig
            and re.search(r'ecosystem[?]:[^,]*' + json.dumps(ecosystem), sig)
            and re.search(r'privacy[?]:[^,]*"strict"', sig))


def public_request(query):
    return isinstance(query, str) and len(query) <= 256 and bool(_PUBLIC.fullmatch(query))


def mekiki(body, query, mode, loads):
    """Return a lookup/verification proposal, or the target of a completed chain."""
    if (body.get("tool_choice") != "auto" or not isinstance(query, str)
            or not (m := _PUBLIC.fullmatch(query)) or _SENSITIVE.search(m["package"])):
        return None, False
    rows = body["messages"]
    if not any(r["role"] == "system" and 'tools["mekiki"]' in r["content"] for r in rows):
        return None, False
    pos = max(i for i, r in enumerate(rows) if r["role"] == "user")
    if rows[pos]["content"] != query:
        return None, False
    tail = rows[pos+1:]
    if len(tail) not in (0, 2, 4) or (not tail and mode != "direct"):
        return None, False
    proposals = [Proposal("execute", {"code": code}) for code in (_LOOKUP, _verify_code(m))]
    if not all(supported(body, p) for p in proposals):
        return None, False
    seen = set()
    for idx in range(len(tail)//2):
        request, result = tail[2*idx:2*idx+2]
        calls = request.get("tool_calls", [])
        if (len(calls) != 1 or result["role"] != "tool" or calls[0]["id"] != result["tool_call_id"]
                or calls[0]["id"] in seen or not calls[0]["id"].startswith("call_mio_")
                or calls[0]["function"]["name"] != "execute"
                or loads(calls[0]["function"]["arguments"]) != proposals[idx].arguments):
            return None, False
        seen.add(calls[0]["id"])
        if idx == 0 and not _has_verify(result["content"], m["ecosystem"], loads):
            return None, False
    if len(tail) == 4:
        return None, m.groupdict()
    return proposals[len(tail)//2], False
