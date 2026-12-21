"""Exercise an isolated, freshly started Muse socket with synthetic inputs only."""
import argparse
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gateway
import retry


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def complete(sock, body):
    conn = gateway.Local("localhost", timeout=120)
    conn.path = str(sock)
    try:
        start = time.monotonic()
        conn.request("POST", "/completion", gateway.dump(body), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        check(reply.status == 200, f"completion HTTP {reply.status}")
        data = gateway.loads(reply.read(1024 * 1024))
        times = data["timings"]
        check(data["stop"] and not data["truncated"] and data["completion_probabilities"], "short result")
        print(f"cache={times['cache_n']} prefill={times['prompt_n']} elapsed={time.monotonic()-start:.3f}", flush=True)
        return data
    finally:
        conn.close()


def probe(sock, log):
    def render(body):
        return gateway.render_text(str(sock), body)

    question = "What is 9 plus 6? Answer with a number."
    def make(text):
        return dict(render({"max_tokens": 5, "messages": [{"role": "user", "content": text}]}), n_probs=3)

    a = make("A\n" + "Remember label one. " * 72 + question)
    b = make("B\n" + "Different task. " * 30 + question)
    first = complete(sock, a)
    complete(sock, b)
    replay = complete(sock, a)
    x, y = first["timings"], replay["timings"]
    check(x["cache_n"] == 0 and y["cache_n"] >= x["prompt_n"]-1
          and y["prompt_n"] == 1 and first["content"] == replay["content"], "replay mismatch")
    check(re.search(r"mio-native restored prefix=[1-9]", log.read_text()), "not restored by Mugen")

    # Leave several plausible tokens for FLEx to rescore, including after
    # the first token. A deterministic digit can saturate both distributions.
    question = "Propose three names for a fast boat. Use English words only."
    clean = dict(make(question), cache_prompt=False, n_predict=10, n_probs=5)
    combined = retry.params(clean, (question, "Boat, Boat, Boat"), render)
    wss = {k: v for k, v in combined.items() if not k.startswith("flex_")}
    flex = {k: v for k, v in combined.items() if not k.startswith("wss_")}
    results = [complete(sock, body) for body in (clean, wss, clean, flex, combined, clean)]
    traces = [gateway.dump(d["completion_probabilities"]) for d in results]
    print("trace groups", [traces.index(t) for t in traces])
    check(traces[0] == traces[2] == traces[5], "normal decoding changed")
    check(len(set(traces)) == 4, "expected four distinct decoding traces")
    events = log.read_text()
    check(re.search(r"offloaded 30/\d+ layers to GPU", events)
          and re.search(r"CUDA0 KV buffer size =\s+[1-9]", events)
          and "K (q8_0)" in events and "V (q8_0)" in events, "expected CUDA and Q8 KV")
    check(len(re.findall(r"mio-native wss norms=[1-9]", events)) == 2
          and len(re.findall(r"mio-native flex tokens=[1-9]", events)) == 2
          and events.count("mio-native reset") == 3 and "fallback=" not in events, "retry or spill failed")
    print("PASS Mugen prefix restored, four distinct traces and two clean resets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket", type=Path)
    parser.add_argument("server_log", type=Path)
    args = parser.parse_args()
    probe(args.socket, args.server_log)
