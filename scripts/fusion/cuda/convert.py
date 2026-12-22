"""Convert the three pinned ML Programs to data-only CUDA plans and FP16 tensors."""
from pathlib import Path
import hashlib
import json
import math
import struct
import sys

import numpy as np
from coremltools.proto import Model_pb2
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[3]
LOCK = json.loads((ROOT / "scripts/fusion/models.lock.json").read_text())
HOME = ROOT / ".local/fusion"


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("source mismatch " + path.name)
    return data


def convert(name, package, dest):
    def read(file):
        path = package / "Data/com.apple.CoreML" / file
        if name == "chat":
            if file == "model.mlmodel":
                return checked(path, hashlib.sha256((ROOT / "crates/amatsukaze/native/akebono/model.mlmodel").read_bytes()).hexdigest())
            return checked(path, "a0f4b75289c45c8df12d1d98ecf27aae44f695b093529b947aee6d8af6502d08")
        key = f"coreml/{package.name}/Data/com.apple.CoreML/{file}"
        return checked(path, LOCK[name]["files"][key][1])

    spec = Model_pb2.Model()
    spec.ParseFromString(read("model.mlmodel"))
    weights = read("weights/weight.bin")
    function = spec.mlProgram.functions["main"]
    block = function.block_specializations[function.opset]
    params, tensors, steps = {}, {}, []
    for op in block.operations:
        outputs = [v.name for v in op.outputs]
        if op.type != "const":
            inputs = {key: [arg.name for arg in value.arguments] for key, value in op.inputs.items()}
            steps.append([op.type, inputs, outputs])
            continue
        key, = outputs
        val = op.attributes["val"]
        shape = [int(d.constant.size) for d in val.type.tensorType.dimensions]
        if val.WhichOneof("value") == "blobFileValue":
            magic, kind, size, at = struct.unpack_from("<IIQQ", weights, val.blobFileValue.offset)
            if magic != 0xDEADBEEF or kind != 1 or size != 2 * math.prod(shape) or at + size > len(weights):
                raise ValueError("unexpected Core ML blob")
            tensors[key] = np.frombuffer(weights, "<f2", size // 2, at).reshape(shape)
        else:
            tensor = val.immediateValue.tensor
            kind = tensor.WhichOneof("value")
            values = getattr(tensor, kind).values
            if kind == "bytes":
                dtype = {10: "<f2", 22: "<i2"}[val.type.tensorType.dataType]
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
    target = Path(sys.argv[1])
    target.mkdir(mode=0o700)
    convert("r0", HOME / "models/r0/coreml/r0_mlp_s0.mlpackage", target)
    convert("chat", HOME / "akebono-128.mlpackage", target)
    convert("jev", HOME / "jev/jevlite-512.mlpackage", target)
