"""Convert the three pinned ML Programs to data-only portable plans and FP16 tensors."""
from pathlib import Path
import json
import math
import struct
import sys

import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mil_schema import lookup, read_program


# The Rust caller checks source packages and the complete output against
# pinned digests. The protobuf reader does not invoke the Core ML runtime.
def convert(name, package, dest):
    def read(file):
        return (package / "Data/com.apple.CoreML" / file).read_bytes()

    function, block = read_program(read("model.mlmodel"))
    weights = read("weights/weight.bin")
    params, tensors, steps = {}, {}, []
    for op in block.operations:
        outputs = [v.name for v in op.outputs]
        if op.type != "const":
            inputs = {entry.key: [arg.name for arg in entry.value.arguments] for entry in op.inputs}
            steps.append([op.type, inputs, outputs])
            continue
        key, = outputs
        val = lookup(op.attributes, "val")
        shape = [int(d.constant.size) for d in val.type.tensor.dimensions]
        if val.HasField("blob"):
            magic, kind, size, at = struct.unpack_from("<IIQQ", weights, val.blob.offset)
            if magic != 0xDEADBEEF or kind != 1 or size != 2 * math.prod(shape) or at + size > len(weights):
                raise ValueError("unexpected Core ML blob")
            tensors[key] = np.frombuffer(weights, "<f2", size // 2, at).reshape(shape)
        else:
            (variant, wrapped), = val.immediate.tensor.ListFields()
            values = wrapped.values
            if variant.name == "bytes_data":
                dtype = {10: "<f2", 22: "<i2"}[val.type.tensor.dtype]
                array = np.frombuffer(values, dtype).reshape(shape)
                if shape and dtype == "<f2":
                    tensors[key] = array
                    continue
                params[key] = array.tolist()
            else:
                params[key] = np.asarray(list(values)).reshape(shape).tolist()
    save_file(tensors, dest / (name + ".safetensors"))
    plan = dict(inputs=[i.name for i in function.inputs], outputs=list(block.outputs),
                ops=steps, constants=params)
    (dest / (name + ".json")).write_text(json.dumps(plan, allow_nan=False, sort_keys=True))
    print(name, len(steps), len(tensors), sum(t.nbytes for t in tensors.values()))


if __name__ == "__main__":
    HOME, target = map(Path, sys.argv[1:])
    target.mkdir(mode=0o700)
    convert("r0", HOME / "models/r0/coreml/r0_mlp_s0.mlpackage", target)
    convert("chat", HOME / "akebono-128.mlpackage", target)
    convert("jev", HOME / "jev/jevlite-512.mlpackage", target)
