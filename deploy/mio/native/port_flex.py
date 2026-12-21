"""Adapt the pinned text-only flex-wss-kit patch to llama.cpp b13171."""
import hashlib
from pathlib import Path
import subprocess
import sys

PATCH_SHA = "9f07f3b1f41557e27174317d6e38946d4b282ac0c76273d675a41d2fab4ed257"
SERVER_SHA = "7b2786eb888209041e7218de667ebe1c69db605f3d42729f9e0675a0983aacc5"


def adapt(raw):
    if hashlib.sha256(raw).hexdigest() != PATCH_SHA:
        raise ValueError("unexpected flex-wss-kit patch")
    s = raw.decode()
    # Different context around t_last_load_progress_ms and an older logging macro.
    s = s.replace('     // keeps the prompts for the next start, the idle slots included\n', '     void destroy() {\n')
    s = s.replace('SRV_ERR("flex: failed to read negative prefill logits\\n");',
                  'SRV_ERR("%s", "flex: failed to read negative prefill logits\\n");')
    # Use the same template and text tokenizer as the positive request. No media.
    s = s.replace('+            oaicompat_chat_params_parse(\n',
                  '+            const json neg_params = oaicompat_chat_params_parse(\n')
    s = s.replace('''+            server_tokens neg_toks = tokenize_chat_prompt(
+                ctx_server.vocab, ctx_server.mctx, neg_session, neg_files, params.chat_input_special, ctx_server.init_opt);
+            flex_neg_tokens = neg_toks.get_tokens();''',
                  '''+            if (ctx_server.mctx || !neg_files.empty()) { throw std::invalid_argument("FLEx requires text only"); }
+            const auto neg = tokenize_input_prompts(ctx_server.vocab, nullptr, neg_params.at("prompt"), true, true, ctx_server.init_opt);
+            flex_neg_tokens = neg.at(0).get_tokens();''')
    return s.encode()


def apply(root, patch):
    original = (root / "tools/server/server-context.cpp").read_bytes()
    if hashlib.sha256(original).hexdigest() != SERVER_SHA:
        raise ValueError("expected unmodified b13171 server-context.cpp")
    data = adapt(patch.read_bytes())
    for flags in (["--check"], []):
        subprocess.run(["git", "apply", *flags, "-"], cwd=root, input=data, check=True)


if __name__ == "__main__":
    apply(Path(sys.argv[1]), Path(sys.argv[2]))
