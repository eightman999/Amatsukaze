"""Read llama.cpp's SSE privately. Forward only locally formatted progress."""
import time


def read_completion(reply, loads, notify, start, timeout):
    """Assemble one bounded completion. Validate the result with gateway.complete."""
    answer, calls, usage = [], {}, {}
    finish = None
    budget = 16 * 1024 * 1024
    last_tick, generation = start, False
    seen_prompt = False
    while True:
        line = reply.readline(min(budget + 1, 2 * 1024 * 1024))
        budget -= len(line)
        now = time.monotonic()
        if now - start >= timeout:
            raise TimeoutError()
        if budget < 0 or not line.endswith(b'\n'):
            raise ValueError("incomplete stream")
        line = line.strip()
        if not line or line.startswith(b':'):
            if not finish and now - last_tick >= 10:
                notify("生成中" if generation else "応答待ち")
                last_tick = now
            continue
        if not line.startswith(b"data:"):
            raise ValueError("unexpected SSE field")
        payload = line[5:].strip()
        if payload == b"[DONE]":
            if not finish or sorted(calls) != list(range(len(calls))):
                raise ValueError("incomplete completion")
            message = {"content": "".join(answer), "tool_calls": [calls[i] for i in range(len(calls))]}
            return {"choices": [{"finish_reason": finish, "message": message}], "usage": usage}

        event = loads(payload)
        if not isinstance(event, dict) or "error" in event:
            raise ValueError("upstream error")
        if event.get("usage"):
            usage = event["usage"]
        p = event.get("prompt_progress")
        if p and not generation:
            done, total, cached = p["processed"], p["total"], p.get("cache", 0)
            if not all(type(x) is int and 0 <= x <= total for x in (total, done, cached)):
                raise ValueError("invalid progress counters")
            if not seen_prompt or now - last_tick >= 8:
                info = f"入力処理 {done:,} / {total:,} トークン"
                if cached:
                    info += f"（うち {cached:,} 再利用）"
                notify(info)
                seen_prompt = True
                last_tick = now
        for choice in event["choices"]:
            if finish or choice.get("index", 0) != 0:
                raise ValueError("unexpected choice")
            delta = choice["delta"]
            # Never copy raw deltas, comments, tool parameters or reasoning into progress.
            if any(delta.get(k) for k in ("content", "tool_calls", "reasoning_content", "reasoning")):
                if not generation or now - last_tick >= 10:
                    notify("生成中")
                    generation = True
                    last_tick = now
            if delta.get("content"):
                answer.append(delta["content"])
            for part in delta.get("tool_calls") or ():
                i = part["index"]
                if type(i) is not int or not 0 <= i < 64:
                    raise ValueError("invalid call index")
                if i not in calls:
                    calls[i] = {"id": part["id"], "type": part["type"],
                                "function": {"name": part["function"]["name"], "arguments": ""}}
                call = calls[i]
                function = part["function"]
                if (part.get("id", call["id"]) != call["id"] or part.get("type", call["type"]) != call["type"]
                        or function.get("name", call["function"]["name"]) != call["function"]["name"]):
                    raise ValueError("conflicting call identity")
                call["function"]["arguments"] += function.get("arguments", "")
            finish = choice.get("finish_reason")
