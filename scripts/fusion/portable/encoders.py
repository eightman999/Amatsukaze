"""PyTorch equivalents of native/{matrix,encoders,swarm,reranker}.hpp."""
import math

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def weights(path, device):
    return {k: v.float() for k, v in load_file(path, device=device).items()}


def linear(w, x, key):
    return F.linear(x, w[key + ".weight"], w.get(key + ".bias"))


def norm(w, x, key):
    return F.layer_norm(x, x.shape[-1:], w[key + ".weight"], w.get(key + ".bias"))


def rms(x, weight):
    return F.rms_norm(x, x.shape[-1:], weight, eps=1e-6)


def conv(w, x, key, pad):
    y = F.conv1d(x.transpose(-1, -2), w[key + ".weight"], w[key + ".bias"],
                 groups=x.shape[-1], padding=pad)
    return y[..., :x.shape[-2]].transpose(-1, -2)


def attention(q, k, v, pos=None, theta=10000, radius=0, causal=False):
    n, d = q.shape
    seq = torch.arange(n, device=q.device)
    phi = (seq if pos is None else pos)[:, None] * theta ** (-torch.arange(32, device=q.device) / 32)
    cs, sn = phi.cos(), phi.sin()

    def rotate(x):
        a, b = x.reshape(n, -1, 64).transpose(0, 1).chunk(2, -1)
        return torch.cat((a * cs - b * sn, a * sn + b * cs), -1)

    scores = (rotate(q) @ rotate(k).mT) * 0.125
    if radius:
        scores.masked_fill_((seq[:, None] - seq).abs() > radius, -torch.inf)
    if causal:
        scores.masked_fill_(seq[:, None] < seq, -torch.inf)
    out = scores.softmax(-1) @ v.reshape(n, -1, 64).transpose(0, 1)
    return out.transpose(0, 1).reshape(n, d)


def miidu_layers(w, x, count, pos=None):
    for i in range(count):
        p = f"layers.{i}."
        h = rms(x, w[p + "attn_norm.weight"])
        a = attention(*(linear(w, h, p + f"attn.{k}_proj") for k in "qkv"), pos=pos)
        x = x + linear(w, a, p + "attn.o_proj")
        h = rms(x, w[p + "ffn_norm.weight"])
        y = F.silu(linear(w, h, p + "ffn.gate_proj")) * linear(w, h, p + "ffn.up_proj")
        x = x + linear(w, y, p + "ffn.down_proj")
    return rms(x, w["final_norm.weight"])


def readout(x, queries, sizes=None):
    y = ((queries @ x.T) / math.sqrt(x.shape[1])).softmax(-1) @ x
    mean = x.mean(0) if sizes is None else sizes @ x / sizes.sum()
    return torch.cat((y.flatten(), mean))


class Miidu:
    def __init__(self, folder, device):
        self.device = device
        base, adapter, self.long = (weights(folder / f"Miidu-{name}-v0.1.safetensors", device)
                                    for name in ["Kaname", "Saguru", "Tabanu"])
        self.enc = {"sym": base}
        for role in ("query", "doc"):
            self.enc[role] = base.copy()
            merged = 0
            for key, weight in base.items():
                pre = "encoder." + key[:-6]
                down = adapter.get(pre + f"down.{role}.weight")
                if down is not None:
                    self.enc[role][key] = weight + adapter[pre + f"up.{role}.weight"] @ down
                    merged += 1
            if merged != 35:
                raise ValueError("adapter layout")

    def chunk(self, text, role):
        w = self.enc[role]
        data = torch.tensor(list(text), device=self.device, dtype=torch.int32)
        bits = ((data[:, None] >> torch.arange(8, device=self.device)) & 1).float() * 2 - 1
        x = linear(w, bits, "stem.in_proj")
        z = torch.cat((conv(w, x, "stem.conv3", 1), conv(w, x, "stem.conv5", 2)), -1)
        x = rms(linear(w, z, "stem.stem_proj"), w["stem.stem_norm.weight"])
        pooled = linear(w, readout(miidu_layers(w, x, 5), w["readout_query"]), "pool_proj")
        y = linear(w, pooled, "out_proj")
        return F.normalize(y, dim=0), pooled, y.norm()

    def encode(self, text, role):
        data = text.encode()
        total = len(data)
        if not 0 < total <= 8192:
            raise ValueError("length")
        if total <= 1024:
            return self.chunk(data, role)[0]
        start, anchor, features, sizes, pos = 0, 0, [], [], []
        while start < total:
            end = min(total, start + 1024)
            while end < total and data[end] & 192 == 128:
                end -= 1
            n = end - start
            unit, pooled, length = self.chunk(data[start:end], "sym")
            anchor = anchor + unit * n
            scale = unit.new_tensor([math.log2(n + 1) / 10, n / total, start / total, end / total])
            features.append(torch.cat((unit * math.sqrt(768), pooled, scale, length.log1p().view(1) / 4)))
            sizes.append(float(n))
            pos.append((start + end) / 2048)
            start = end
        w = self.long
        x = rms(linear(w, torch.stack(features), "in_proj"), w["in_norm.weight"])
        x = miidu_layers(w, x, 3, x.new_tensor(pos))
        out = readout(x, w["readout_queries"], x.new_tensor(sizes))
        pooled = rms(linear(w, out, "pool_proj"), w["pool_norm.weight"])
        return F.normalize(linear(w, pooled, "out_proj") + w["alpha_res"] * F.normalize(anchor, dim=0), dim=0)


def swarm(w, text):
    data = text.encode()
    punctuation = b" \t\n\r.,;:!?()[]{}<>\"'`=+-*/\\|@#$_"
    structure = bytes(b for i, b in enumerate(data[-144:]) if i % 2 == 0 or b in punctuation)
    views = [list(v.rjust(96, b" ")) for v in (data[-12:], data[-96:], structure[-96:])]
    ids = torch.tensor(views, device=w["e0"].device).view(3, 32, 3)
    x = sum(w[f"e{i}"][ids[:, :, i]] for i in range(3))
    for b in range(4):
        p = f"blks.{b}."
        u = F.linear(rms(x, w[p + "n1"]), w[p + "wi"]).reshape(3, 32, 8, 32)
        matrix = w[p + "U"].mT @ w[p + "W"] * .8
        gain = w[p + "la"].sigmoid().view(8, 32)
        h = x.new_zeros(3, 8, 32)
        states = []
        for row in u.unbind(1):
            delta = torch.bmm(h.transpose(0, 1), matrix).transpose(0, 1)
            h = gain * h + (1 - gain) * (row + delta).tanh()
            states.append(h)
        x = x + F.linear(torch.stack(states, 1).flatten(2), w[p + "wo"])
        gate, up = F.linear(rms(x, w[p + "n2"]), w[p + "wgu"]).chunk(2, -1)
        x = x + F.linear(F.silu(gate) * up, w[p + "wd"])
    x = rms(x, w["nf"])
    mix = w["comm_router.layer_logits"].softmax(-1)
    value = 0
    for b in range(4):
        p = f"af_blocks.{b}."
        m = norm(w, x, p + "norm_conv")
        x = x + conv(w, m, p + "conv.conv", 6) * linear(w, m, p + "conv_gate").sigmoid()
        m = norm(w, x, p + "norm_mix")
        q, k, v, g = linear(w, m, p + "mixer.qkvg").chunk(4, -1)
        def heads(a):
            return a.reshape(3, 32, 8, 32).transpose(1, 2)
        decay = F.logsigmoid(2 + linear(w, m, p + "mixer.decay_proj")).transpose(1, 2).cumsum(-1)
        mask = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).tril().exp().tril()
        result = ((heads(F.silu(q)) @ heads(F.silu(k)).mT) * mask) @ heads(v)
        x = x + linear(w, result.transpose(1, 2).flatten(2) * F.silu(g), p + "mixer.proj")
        m = norm(w, x, p + "norm_mlp")
        y = F.silu(linear(w, m, p + "w_gate")) * linear(w, m, p + "w_up")
        x = x + linear(w, y, p + "w_down")
        value = value + mix[b] * x[:, -1]
    unit = F.normalize(value, dim=-1)
    consensus = F.normalize((unit @ unit.T).mean(-1).softmax(0) @ unit, dim=0)
    return torch.cat((F.normalize(unit * .65 + consensus * .35, dim=-1), consensus[None]))


def verify(w, ids):
    x = norm(w, w["model.embeddings.tok_embeddings.weight"][ids], "model.embeddings.norm")
    for layer in range(10):
        p = f"model.layers.{layer}."
        h = norm(w, x, p + "attn_norm") if layer else x
        fused = linear(w, h, p + "attn.Wqkv")
        local = layer % 3 != 0
        y = attention(*fused.chunk(3, -1), theta=10000 if local else 160000, radius=64 if local else 0)
        x = x + linear(w, y, p + "attn.Wo")
        h = norm(w, x, p + "mlp_norm")
        gate, up = linear(w, h, p + "mlp.Wi").chunk(2, -1)
        x = x + linear(w, F.gelu(gate) * up, p + "mlp.Wo")
    h = F.gelu(linear(w, norm(w, x[0], "model.final_norm"), "head.dense"))
    return linear(w, norm(w, h, "head.norm"), "classifier").item()


def reference(w, ids):
    def block(x, name):
        h = linear(w, norm(w, x, name + ".a"), name + ".qkv")
        x = x + linear(w, attention(*h.chunk(3, -1), causal=True), name + ".proj")
        gate, up = linear(w, norm(w, x, name + ".b"), name + ".up").chunk(2, -1)
        return x + linear(w, F.silu(gate) * up, name + ".down")
    x = h = block(w["embedding.weight"][ids], "front")
    for i in range(3):
        x = x + w["cycle"][i]
        if i:
            x = x + .1 * h
        x = block(block(x, "shared1"), "shared2")
    return norm(w, block(x, "back")[-1], "norm") @ w["embedding.weight"].T
