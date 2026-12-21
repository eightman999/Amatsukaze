"""Execute only the MIL primitives used by the three pinned models."""
import json

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


class Plan:
    def __init__(self, root, name, device):
        plan = json.loads((root / (name + ".json")).read_text())
        self.device = device
        self.half_dtype = torch.float32 if device == "cpu" else torch.float16
        self.constants = plan["constants"]
        self.constants.update(load_file(root / (name + ".safetensors"), device=device))
        if device == "cpu":
            for key, value in self.constants.items():
                if isinstance(value, torch.Tensor) and value.dtype == torch.float16:
                    self.constants[key] = value.float()
        self.inputs = plan["inputs"]
        self.outputs = plan["outputs"]
        self.ops = plan["ops"]

    def __call__(self, **inputs):
        if inputs.keys() != set(self.inputs):
            raise ValueError("invalid input")
        values = self.constants.copy()
        values.update(inputs)
        for op, args, outputs in self.ops:
            a = {k: [values[n] for n in names] if k == "values" else values[names[0]]
                 for k, names in args.items()}
            x, y, axis = a.get("x"), a.get("y"), a.get("axis")
            if op == "linear":
                r = F.linear(x, a["weight"], a.get("bias"))
            elif op == "tanh":
                r = x.tanh()
            elif op == "cast":
                r = x.to({"fp16": self.half_dtype, "fp32": torch.float32,
                          "int16": torch.int16, "int32": torch.int32}[a["dtype"]])
            elif op == "add":
                r = x + y
            elif op == "mul":
                r = x * y
            elif op == "sub":
                r = x - y
            elif op == "greater_equal":
                r = x >= y
            elif op == "select":
                r = torch.where(a["cond"], a["a"], a["b"])
            elif op == "gather" and axis == a["batch_dims"] == 0:
                r = F.embedding(a["indices"].long(), x)
            elif op == "layer_norm":
                dim, = a["axes"]
                h = x.movedim(dim, -1)
                r = F.layer_norm(h, (h.shape[-1],), a.get("gamma"), a.get("beta"),
                                 a["epsilon"]).movedim(-1, dim)
            elif op == "reshape":
                r = x.reshape(a["shape"])
            elif op == "transpose":
                r = x.permute(a["perm"])
            elif op == "squeeze":
                r = x.squeeze(tuple(a["axes"]))
            elif op == "expand_dims":
                dim, = a["axes"]
                r = x.unsqueeze(dim)
            elif op == "split":
                r = x.split(a["split_sizes"], dim=axis)
            elif op == "concat" and not a["interleave"]:
                r = torch.cat(a["values"], dim=axis)
            elif op == "stack":
                r = torch.stack(a["values"], dim=axis)
            elif op == "matmul":
                r = (x.mT if a["transpose_x"] else x) @ (y.mT if a["transpose_y"] else y)
            elif op == "softmax":
                r = x.softmax(dim=axis)
            elif op == "silu":
                r = F.silu(x)
            elif op == "gelu" and a["mode"] == "EXACT":
                r = F.gelu(x)
            elif op == "reduce_sum":
                r = x.sum(dim=tuple(a["axes"]), keepdim=a["keep_dims"])
            elif op == "conv" and a["pad_type"] == "valid":
                r = F.conv2d(x, a["weight"], a.get("bias"), stride=a["strides"],
                             dilation=a["dilations"], groups=a["groups"])
            elif op == "slice_by_index":
                r = x[tuple(slice(b, None if mask else e)
                            for b, e, mask in zip(a["begin"], a["end"], a["end_mask"], strict=True))]
            else:
                raise ValueError("unsupported op " + op)
            if len(outputs) == 1:
                values[outputs[0]] = r
            else:
                values.update(zip(outputs, r, strict=True))
        return {name: values[name] for name in self.outputs}
