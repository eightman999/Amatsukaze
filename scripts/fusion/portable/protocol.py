"""Device policy and text normalization, independent of model loading."""
import unicodedata


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def select_device(requested, cuda_available):
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    if requested == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested but is unavailable")
    if requested not in ("cpu", "cuda"):
        raise ValueError("unknown backend")
    return requested
