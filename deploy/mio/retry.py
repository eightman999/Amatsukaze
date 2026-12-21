"""One bounded negative example for a text-only retry on the private Muse socket."""
import re

from deliberation import _PRIVATE, tool_task

_RECHECK = re.compile(r"(?:前|直前|さっき)の回答を(?:見直して|再検討して|やり直して)(?:ください)?[。！! ]*")


def eligible(question, draft):
    # Keep the negative prefill small and never interpret chat-template delimiters.
    return all(isinstance(s, str) and s.strip() and len(s.encode()) <= 768
               and "<|" not in s and "|>" not in s and not _PRIVATE.search(s)
               for s in (question, draft))


def previous(messages):
    if len(messages) < 3:
        return None
    q, a, last = messages[-3:]
    if ([q["role"], a["role"], last["role"]] != ["user", "assistant", "user"]
            or not _RECHECK.fullmatch(last["content"].strip()) or a.get("tool_calls")
            or not eligible(q["content"], a["content"]) or tool_task(q["content"])):
        return None
    if any(row["role"] != "system" for row in messages[:-3]):
        return None
    return q["content"], a["content"]


def params(positive, failure, render):
    question, draft = failure
    # No previous tools, system prompt, memory or other turns in the companion sequence.
    negative = render({"max_tokens": 1, "messages": [
        {"role": "user", "content": question}, {"role": "assistant", "content": draft},
        {"role": "user", "content": "この回答には誤りがあります。もう一度答えてください。"}]})
    return dict(positive, cache_prompt=False, n_predict=min(512, positive["n_predict"]),
                wss_scale=0.04, wss_seed=241, flex_lambda=0.4, flex_alpha=0.01,
                flex_neg_prompt=negative["prompt"])
