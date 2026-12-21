"""Read only the ML Program fields consumed by convert.py.

Wire field numbers follow Core ML Model.proto and MIL.proto. Maps are read as
repeated key/value entries. No Apple framework or generated SDK is imported.
"""
from google.protobuf import descriptor_pb2, message_factory


def _model_type():
    schema = descriptor_pb2.FileDescriptorProto(name="portable.proto", syntax="proto3")
    field = descriptor_pb2.FieldDescriptorProto

    def message(name, *fields):
        msg = schema.message_type.add(name=name)
        for number, key, kind in fields:
            repeated = kind.endswith("*")
            kind = kind.removesuffix("*")
            item = msg.field.add(name=key, number=number,
                                 label=field.LABEL_REPEATED if repeated else field.LABEL_OPTIONAL)
            if kind.isupper():
                item.type = getattr(field, "TYPE_" + kind)
            else:
                item.type = field.TYPE_MESSAGE
                item.type_name = "." + kind

    message("Model", (502, "program", "Program"))
    message("Program", (2, "functions", "FunctionEntry*"))
    message("FunctionEntry", (1, "key", "STRING"), (2, "value", "Function"))
    message("Function", (1, "inputs", "Named*"), (2, "opset", "STRING"),
            (3, "blocks", "BlockEntry*"))
    message("BlockEntry", (1, "key", "STRING"), (2, "value", "Block"))
    message("Block", (2, "outputs", "STRING*"), (3, "operations", "Operation*"))
    message("Operation", (1, "type", "STRING"), (2, "inputs", "InputEntry*"),
            (3, "outputs", "Named*"), (5, "attributes", "Attribute*"))
    message("Named", (1, "name", "STRING"))
    message("InputEntry", (1, "key", "STRING"), (2, "value", "Argument"))
    message("Argument", (1, "arguments", "Named*"))
    message("Attribute", (1, "key", "STRING"), (2, "value", "Value"))
    message("Value", (2, "type", "ValueType"), (3, "immediate", "Immediate"), (5, "blob", "Blob"))
    message("ValueType", (1, "tensor", "TensorType"))
    message("TensorType", (1, "dtype", "INT32"), (3, "dimensions", "Dimension*"))
    message("Dimension", (1, "constant", "Size"))
    message("Size", (1, "size", "UINT64"))
    message("Blob", (2, "offset", "UINT64"))
    message("Immediate", (1, "tensor", "Tensor"))
    kinds = ["FLOAT", "INT32", "BOOL", "STRING", "INT64", "DOUBLE", "BYTES"]
    variants = []
    for number, kind in enumerate(kinds, 1):
        wrapper = kind.title() + "Values"
        message(wrapper, (1, "values", kind if kind == "BYTES" else kind + "*"))
        variants.append((number, kind.lower() + "_data", wrapper))
    message("Tensor", *variants)
    return message_factory.GetMessages([schema])["Model"]


def lookup(entries, key):
    value, = [entry.value for entry in entries if entry.key == key]
    return value


def read_program(data):
    program = _model_type().FromString(data).program
    function = lookup(program.functions, "main")
    return function, lookup(function.blocks, function.opset)
