"""GGUF static router sidecar (experimental) and bit-exact `.widx v1` Engram row-ID hasher.

Two distinct static-weight mechanisms:
1. `WidxDirectEngramHasher` (`mode="row_id_only"`):
   Parses `SEC_ENGRAM_HASH_META` (section 3, section table offset 104) from a `.widx v1`
   index into RAM once at startup and computes deterministic DeepSeek L1/L14 Engram
   row IDs using bit-exact signed i64 wrapping multiplication -> XOR -> Euclidean modulo
   (`engram.rs:hash_sequence` / `engram_runtime.py:hash_sequence`). Does NOT read FP8
   weight rows from disk (row-ID hashing only, distinct from full weight-row lookup).
2. `GgufStaticRouterIndex` (experimental, disabled by default unless `MIO_GWIDX_ENABLE=1`):
   1-bit Hamming scanner over a GGUF static MoE router sidecar.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import struct
from typing import Any

import numpy as np

# GGUF constants (v2/v3)
GGUF_MAGIC = b"GGUF"
GGUF_TYPE_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

# WIDX v1 Engram constants (must match weight-index/src/rust/{widx_format.rs,engram.rs})
WIDX_MAGIC = b"WIDX"
WIDX_VERSION = 1
WIDX_SECTION_TABLE_OFFSET = 104
WIDX_SECTION_ENTRY_SIZE = 32
SEC_ENGRAM_HASH_META = 3
ENGRAM_VALID_LAYERS = (1, 14)
ENGRAM_MAX_NGRAM = 4
ENGRAM_N_HEADS = 8
ENGRAM_COLS = (ENGRAM_MAX_NGRAM - 1) * ENGRAM_N_HEADS  # 24
ENGRAM_LAYER_RECORD_BYTES = 4 + 2 + 2 + 8 + ENGRAM_COLS * 8 * 2 + ENGRAM_MAX_NGRAM * 8 + 16  # 448
_I64_MAX = (1 << 63) - 1
_U64_MASK = (1 << 64) - 1
_U64_MOD = 1 << 64


def _wrap_i64(val: int) -> int:
    """Wrap arbitrary Python int into signed 64-bit two's-complement range (Rust i64)."""
    v = val & _U64_MASK
    return v - _U64_MOD if v >= (1 << 63) else v


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def _skip_value(f, vtype: int) -> None:
    if vtype == 8:  # STRING
        n = _read_u64(f)
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:  # ARRAY
        etype = _read_u32(f)
        count = _read_u64(f)
        if etype in GGUF_TYPE_SIZES:
            f.seek(count * GGUF_TYPE_SIZES[etype], os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(f, etype)
    elif vtype in GGUF_TYPE_SIZES:
        f.seek(GGUF_TYPE_SIZES[vtype], os.SEEK_CUR)
    else:
        raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def _read_value(f, vtype: int) -> Any:
    if vtype == 8:
        return _read_str(f)
    if vtype == 4:
        return _read_u32(f)
    if vtype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:
        return bool(struct.unpack("<B", f.read(1))[0])
    if vtype == 10:
        return _read_u64(f)
    if vtype == 9:
        etype = _read_u32(f)
        count = _read_u64(f)
        if etype == 8:
            return [_read_str(f) for _ in range(count)]
        if etype in GGUF_TYPE_SIZES:
            f.seek(count * GGUF_TYPE_SIZES[etype], os.SEEK_CUR)
            return None
        for _ in range(count):
            _skip_value(f, etype)
        return None
    _skip_value(f, vtype)
    return None


def inspect_gguf_header(path: Path, read_tokens: bool = False) -> dict[str, Any]:
    """Read GGUF tensor directory (+ optional vocab tokens) without loading tensor data."""
    with Path(path).open("rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path}")
        version = _read_u32(f)
        tensor_count = _read_u64(f)
        kv_count = _read_u64(f)
        alignment = 32
        tokens: list[str] | None = None
        arch = ""
        for _ in range(kv_count):
            key = _read_str(f)
            vtype = _read_u32(f)
            if key == "general.alignment":
                alignment = int(_read_value(f, vtype) or 32)
            elif key == "general.architecture":
                arch = str(_read_value(f, vtype) or "")
            elif read_tokens and key == "tokenizer.ggml.tokens":
                tokens = _read_value(f, vtype)
            else:
                _skip_value(f, vtype)
        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(tensor_count):
            name = _read_str(f)
            ndims = _read_u32(f)
            dims = [_read_u64(f) for _ in range(ndims)]
            ggml_type = _read_u32(f)
            offset = _read_u64(f)
            tensors[name] = {"dims": dims, "type": ggml_type, "offset": offset}
        pos = f.tell()
        data_offset = (pos + alignment - 1) & ~(alignment - 1)
    return {
        "version": version,
        "arch": arch,
        "alignment": alignment,
        "data_offset": data_offset,
        "tensors": tensors,
        "tokens": tokens,
    }


def _read_float_matrix(path: Path, data_offset: int, tinfo: dict[str, Any]) -> np.ndarray:
    """Read an F32 / F16 / BF16 2D tensor [rows, cols] as float32."""
    dims = tinfo["dims"]
    cols, rows = int(dims[0]), int(dims[1])
    gtype = int(tinfo["type"])
    abs_off = data_offset + int(tinfo["offset"])
    count = rows * cols
    with Path(path).open("rb") as f:
        f.seek(abs_off)
        if gtype == GGML_TYPE_F32:
            raw = f.read(count * 4)
            return np.frombuffer(raw, dtype="<f4").reshape(rows, cols).copy()
        if gtype == GGML_TYPE_F16:
            raw = f.read(count * 2)
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(rows, cols)
        if gtype == GGML_TYPE_BF16:
            raw = f.read(count * 2)
            u16 = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return u16.view(np.float32).reshape(rows, cols).copy()
    raise ValueError(f"Unsupported float tensor type: {gtype}")


def build_router_sidecar(
    gguf_path: Path,
    out_path: Path,
    proj_dim: int = 128,
    max_layers: int = 8,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Build an experimental `.npz` static router prototype sidecar from a GGUF MoE model."""
    info = inspect_gguf_header(gguf_path, read_tokens=False)
    tensors = info["tensors"]
    gate_names = []
    for lyr in range(max_layers):
        name = f"blk.{lyr}.ffn_gate_inp.weight"
        if name in tensors and tensors[name]["type"] in (GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16):
            gate_names.append((lyr, name))
    if not gate_names:
        raise ValueError(f"No float MoE router gates found in {gguf_path}")

    first_mat = _read_float_matrix(gguf_path, info["data_offset"], tensors[gate_names[0][1]])
    hidden_dim = first_mat.shape[1]
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((hidden_dim, proj_dim)).astype(np.float32) / math.sqrt(proj_dim)

    all_codes = []
    all_ids = []
    for lyr, name in gate_names:
        mat = first_mat if lyr == gate_names[0][0] else _read_float_matrix(gguf_path, info["data_offset"], tensors[name])
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        unit = mat / np.maximum(norms, 1e-12)
        sketched = unit @ proj
        bits = np.packbits((sketched >= 0.0).astype(np.uint8), axis=1)
        all_codes.append(bits)
        for e in range(mat.shape[0]):
            all_ids.append((lyr << 16) | e)

    codes = np.concatenate(all_codes, axis=0)
    ids = np.asarray(all_ids, dtype=np.uint32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        codes=codes,
        ids=ids,
        proj_dim=np.int32(proj_dim),
        hidden_dim=np.int32(hidden_dim),
        seed=np.int64(seed),
        arch=np.array(info["arch"]),
    )
    return {
        "out_path": str(out_path),
        "arch": info["arch"],
        "layers_indexed": len(gate_names),
        "total_experts": int(len(ids)),
        "proj_dim": proj_dim,
        "size_bytes": out_path.stat().st_size,
    }


class GgufStaticRouterIndex:
    """Experimental 1-bit Hamming scanner over a GGUF static MoE router sidecar."""

    MODE = "experimental_router_sketch"

    def __init__(self, npz_path: Path) -> None:
        data = np.load(str(npz_path), allow_pickle=False)
        self.codes: np.ndarray = data["codes"]
        self.ids: np.ndarray = data["ids"]
        self.proj_dim: int = int(data["proj_dim"])
        if self.codes.ndim != 2 or self.codes.shape[0] != len(self.ids) or len(self.ids) == 0:
            raise ValueError("Invalid GGUF router sidecar shapes")
        self.n_bytes: int = self.codes.shape[1]
        self._popcnt = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def _query_bits(self, text: str) -> np.ndarray:
        raw = text.encode("utf-8", errors="ignore")
        acc = np.zeros(self.proj_dim, dtype=np.float32)
        for n in (3, 5):
            if len(raw) < n:
                continue
            step = max(1, len(raw) // 96)
            for i in range(0, len(raw) - n + 1, step):
                digest = hashlib.blake2b(raw[i : i + n], digest_size=16).digest()
                bits = np.unpackbits(np.frombuffer(digest, dtype=np.uint8))
                reps = (self.proj_dim + len(bits) - 1) // len(bits)
                tiled = np.tile(bits, reps)[: self.proj_dim]
                acc += np.where(tiled > 0, 1.0, -1.0)
        return np.packbits((acc >= 0.0).astype(np.uint8))

    def scan(self, text: str, top_k: int = 12) -> tuple[bytes, frozenset[int]]:
        q_bits = self._query_bits(text)
        xor = np.bitwise_xor(self.codes, q_bits[None, :])
        dists = self._popcnt[xor].sum(axis=1)
        k = min(top_k, len(self.ids))
        top_idx = np.argpartition(dists, k - 1)[:k]
        top_idx = top_idx[np.argsort(dists[top_idx], kind="stable")]
        row_ids = [int(self.ids[i]) for i in top_idx]
        sig = ("gwidx:" + " ".join(f"{r:x}" for r in row_ids)).encode("ascii")
        return sig, frozenset(row_ids)


class WidxDirectEngramHasher:
    """Bit-exact `.widx v1` Engram N-gram row-ID hasher (row-ID hashing ONLY; no weight-row I/O).

    Parses ONLY `SEC_ENGRAM_HASH_META` (section 3, section table at offset 104) from `.widx v1`
    into RAM once at startup. Computes exact 24-column Engram L1/L14 row IDs bit-identical to
    `weight-index/src/rust/engram.rs:hash_sequence` (signed i64 wrapping_mul -> XOR -> rem_euclid).

    Strict validation:
      - Rejects unknown layer IDs (must be 1 or 14 and present in metadata; never silently falls back).
      - Rejects out-of-range token IDs (never silently substitutes pad).
      - Rejects truncated/corrupt headers, section bounds, zero/overflow primes, or tokenizer mismatch.
    """

    MODE = "row_id_only"

    def __init__(
        self,
        widx_path: Path,
        tokenizer_path: Path | None,
        layer_id: int = 1,
        max_tokens: int = 64,
    ) -> None:
        self.widx_path = Path(widx_path)
        self.layer_id = int(layer_id)
        if self.layer_id not in ENGRAM_VALID_LAYERS:
            raise ValueError(f"unsupported engram layer_id {self.layer_id} (expected 1 or 14)")
        self.max_tokens = max(4, int(max_tokens))

        self.tokenizer = None

        file_size = self.widx_path.stat().st_size
        if file_size < WIDX_SECTION_TABLE_OFFSET:
            raise ValueError(f"WIDX file truncated ({file_size} bytes)")

        with self.widx_path.open("rb") as f:
            fixed_hdr = f.read(WIDX_SECTION_TABLE_OFFSET)
            if len(fixed_hdr) < WIDX_SECTION_TABLE_OFFSET or fixed_hdr[:4] != WIDX_MAGIC:
                raise ValueError("Invalid WIDX magic or truncated header")
            _magic, ver, _flags, _tot, _ts, _seed, _sc, sec_cnt = struct.unpack_from("<4sHHQQQII", fixed_hdr, 0)
            if ver != WIDX_VERSION:
                raise ValueError(f"Unsupported WIDX version {ver}")
            if sec_cnt == 0 or sec_cnt > 128:
                raise ValueError(f"Invalid WIDX section count {sec_cnt}")
            table_bytes = sec_cnt * WIDX_SECTION_ENTRY_SIZE
            if WIDX_SECTION_TABLE_OFFSET + table_bytes > file_size:
                raise ValueError("WIDX section table truncated")
            table = f.read(table_bytes)
            if len(table) != table_bytes:
                raise ValueError("WIDX section table short read")

            buf = None
            for i in range(sec_cnt):
                sec_id, _sf, off, length, _pref = struct.unpack_from(
                    "<IIQQQ", table, i * WIDX_SECTION_ENTRY_SIZE
                )
                if sec_id == SEC_ENGRAM_HASH_META:
                    if length < 12 or off + length > file_size:
                        raise ValueError("SEC_ENGRAM_HASH_META out of file bounds")
                    f.seek(off)
                    buf = f.read(length)
                    if len(buf) != length:
                        raise ValueError("SEC_ENGRAM_HASH_META short read")
                    break
            if buf is None:
                raise ValueError("SEC_ENGRAM_HASH_META not found in .widx")

        comp_vocab, pad_comp, map_len = struct.unpack_from("<III", buf, 0)
        if map_len == 0:
            raise ValueError("EngramHashMeta empty token_map")
        pos = 12
        if pos + map_len * 4 > len(buf):
            raise ValueError("EngramHashMeta token_map truncated")
        self.compressed_vocab_size = int(comp_vocab)
        self.pad_comp = int(pad_comp)
        self.token_map = np.frombuffer(buf, dtype="<u4", count=map_len, offset=pos).copy()
        pos += map_len * 4

        self.layer_params: dict[int, dict[str, Any]] = {}
        for _ in range(2):
            if pos + ENGRAM_LAYER_RECORD_BYTES > len(buf):
                raise ValueError("EngramHashMeta layer record truncated")
            lid, _sid, _r, num_emb = struct.unpack_from("<IHHQ", buf, pos)
            if int(lid) not in ENGRAM_VALID_LAYERS:
                raise ValueError(f"Unexpected Engram layer_id in metadata: {lid}")
            pos += 16
            primes_u64 = np.frombuffer(buf, dtype="<u8", count=ENGRAM_COLS, offset=pos).copy()
            pos += ENGRAM_COLS * 8
            for p in primes_u64:
                p_int = int(p)
                if p_int == 0 or p_int > _I64_MAX:
                    raise ValueError(f"Invalid engram prime {p_int}")
            offsets_u64 = np.frombuffer(buf, dtype="<u8", count=ENGRAM_COLS, offset=pos).copy()
            pos += ENGRAM_COLS * 8
            mults_i64 = np.frombuffer(buf, dtype="<i8", count=ENGRAM_MAX_NGRAM, offset=pos).copy()
            pos += ENGRAM_MAX_NGRAM * 8
            pos += 16  # skip weight_base_off, scale_base_off
            self.layer_params[int(lid)] = {
                "num_embeddings": int(num_emb),
                "primes": [int(p) for p in primes_u64],
                "offsets": [int(o) for o in offsets_u64],
                "mults": [int(m) for m in mults_i64],
            }

        if self.layer_id not in self.layer_params:
            raise ValueError(f"Requested layer_id {self.layer_id} absent from WIDX metadata")

        if tokenizer_path is not None:
            from tokenizers import Tokenizer
            self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
            vocab_size = int(self.tokenizer.get_vocab_size())
            if vocab_size <= 0 or vocab_size > len(self.token_map):
                raise ValueError(
                    f"Tokenizer vocab_size ({vocab_size}) incompatible with WIDX token_map ({len(self.token_map)})"
                )

    def hash_sequence(
        self,
        token_ids: list[int],
        layer_id: int | None = None,
        salt_shift: bool = False,
    ) -> np.ndarray:
        """Compute exact [seq_len, 24] Engram row IDs matching Rust engram.rs bit-for-bit."""
        lid = self.layer_id if layer_id is None else int(layer_id)
        if lid not in self.layer_params:
            raise ValueError(f"unsupported engram layer_id {lid} (expected 1 or 14)")
        lp = self.layer_params[lid]
        primes = lp["primes"]
        offsets = lp["offsets"]
        mults = lp["mults"]
        tmap = self.token_map
        tmap_len = len(tmap)
        pad = self.pad_comp

        comp: list[int] = []
        for tid in token_ids:
            t_int = int(tid)
            if t_int < 0 or t_int >= tmap_len:
                raise ValueError(f"token_id {t_int} out of range ({tmap_len})")
            comp.append(int(tmap[t_int]))

        seq_len = len(comp)
        out = np.empty((seq_len, ENGRAM_COLS), dtype=np.int64)
        for pos in range(seq_len):
            toks = [comp[pos - s] if pos >= s else pad for s in range(ENGRAM_MAX_NGRAM)]
            prods = [_wrap_i64(toks[s] * mults[s]) for s in range(ENGRAM_MAX_NGRAM)]
            rolling = prods[0]
            for ng in range(1, ENGRAM_MAX_NGRAM):
                rolling = _wrap_i64(rolling ^ prods[ng])
                col_base = (ng - 1) * ENGRAM_N_HEADS
                for h in range(ENGRAM_N_HEADS):
                    col = col_base + h
                    prime = primes[col]
                    # Python `%` with positive prime equals Rust i64::rem_euclid(prime).
                    rem = rolling % prime
                    row_id = rem + offsets[col]
                    if salt_shift:
                        row_id = (rem + (prime // 2)) % prime + offsets[col]
                    out[pos, col] = row_id
        return out

    def hash_text(self, text: str) -> tuple[bytes, frozenset[int]]:
        """Tokenize text and return `(signature_bytes, row_id_set)` using row-ID hashing only."""
        if self.tokenizer is None:
            raise ValueError("Tokenizer is required for WidxDirectEngramHasher.hash_text")
        ids = [int(i) for i in self.tokenizer.encode(text, add_special_tokens=False).ids[: self.max_tokens]]
        if not ids:
            return b"", frozenset()
        matrix = self.hash_sequence(ids, layer_id=self.layer_id)
        tmap = self.token_map
        pad = self.pad_comp
        row_ids: set[int] = set()
        for pos, tid in enumerate(ids):
            t0 = int(tmap[tid])
            if t0 != pad:
                row_ids.add((1 << 36) | t0)
            # 2-gram heads 0..1 (cols 0, 1) and 3-gram heads 0..1 (cols 8, 9)
            row_ids.add(int(matrix[pos, 0]))
            row_ids.add(int(matrix[pos, 1]))
            row_ids.add(int(matrix[pos, 8]))
            row_ids.add(int(matrix[pos, 9]))
        sig = ("widx:" + " ".join(f"{r:x}" for r in sorted(row_ids)[:16])).encode("ascii")
        return sig, frozenset(row_ids)
