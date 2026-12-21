#!/usr/bin/env python3
"""Read-only stdio MCP tool. Only rank the candidate texts supplied by the caller."""
import http.client
import json
from pathlib import Path
import sys

NAME = "minidora_rank"
TOOL = {
    "name": NAME,
    "description": "Rank a supplied list of text excerpts by relevance to a query using local MiniDora Swarm. Returns zero-based indices. Does not read files or stored memory.",
    "inputSchema": {"type": "object", "required": ["query", "candidates"], "additionalProperties": False,
                    "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 8192},
                                   "candidates": {"type": "array", "minItems": 1, "maxItems": 64,
                                                  "items": {"type": "string", "minLength": 1, "maxLength": 8192}}}},
    "annotations": {"readOnlyHint": True, "openWorldHint": False},
}


def rank(args):
    payload = json.dumps({"query": args["query"], "candidates": args["candidates"]}).encode()
    key = (Path.home() / ".config/amatsukaze/mio.key").read_text().strip()
    conn = http.client.HTTPConnection("127.0.0.1", 18768, timeout=15)
    try:
        conn.request("POST", "/v1/minidora/rank", payload,
                     {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("rank failed")
        indices = json.loads(response.read(4096))["indices"]
        if sorted(indices) != list(range(len(args["candidates"]))):
            raise ValueError("bad ranking")
        return indices
    finally:
        conn.close()


def handle(req):
    method = req.get("method")
    if "id" not in req:
        return
    reply = {"jsonrpc": "2.0", "id": req["id"]}
    if method == "initialize":
        version = req["params"]["protocolVersion"]
        if version not in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"):
            version = "2025-06-18"
        result = {"protocolVersion": version, "capabilities": {"tools": {}},
                  "serverInfo": {"name": "minidora", "version": "1.0.0"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [TOOL]}
    elif method == "tools/call" and req["params"].get("name") == NAME:
        try:
            content = json.dumps({"indices": rank(req["params"]["arguments"])})
            result = {"content": [{"type": "text", "text": content}]}
        except (KeyError, TypeError, ValueError, OSError, http.client.HTTPException):
            result = {"isError": True, "content": [{"type": "text", "text": "MiniDora ranking unavailable"}]}
    else:
        return dict(reply, error={"code": -32601, "message": "Unknown method"})
    return dict(reply, result=result)


if __name__ == "__main__":
    for line in sys.stdin.buffer:
        try:
            response = handle(json.loads(line))
        except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
            response = dict(jsonrpc="2.0", id=None, error={"code": -32600, "message": "Invalid request"})
        if response:
            print(json.dumps(response), flush=True)
