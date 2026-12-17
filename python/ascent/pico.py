"""PICO model containers: v1 (compatible with SONAPSE-PICO runtime.py and sonapse-pico-c99) and v2 (compact binary).

v1 layout (little-endian), as defined by SONAPSE-PICO (Kai Piper, MIT):
  0 4s magic b"PICO" | 4 u16 version=1 | 6 u16 flags=0 | 8 u32 header_len (<=65536)
  12 UTF-8 JSON header {"model": cfg, "tensors": [...], "meta": {...}}
  zero padding to 8-byte alignment, then payload; final 32 bytes = SHA-256 of all preceding bytes.
  dtypes: i8 / i4 (per-row f16 symmetric scale), f16, f32. i4 = signed nibbles, low nibble first.

v2 layout (ASCENT proposal, see docs/PICO_V2.md):
  0 4s magic b"PIC2" | 4 u8 version=2 | 5 u8 kind (0=gru) | 6 u16 in_dim | 8 u16 hidden | 10 u16 out_dim
  12 u8 n_tensors | 13 u8 flags (0) | 14 u16 reserved (0)
  16 n_tensors x 6-byte descriptors: u8 tensor_id, u8 dtype_code, u16 rows, u16 cols
     dtype_code: 2,3,4,8 = signed b-bit symmetric quantised with per-row f16 scales; 16 = f16; 32 = f32
  payload, in descriptor order: [rows x f16 scales if quantised] then data. Quantised data is an LSB-first
  bitstream of b-bit two's-complement integers, row-major, padded to a whole byte per tensor.
  final 8 bytes = first 8 bytes of SHA-256 of all preceding bytes (integrity, not authentication).
"""
from __future__ import annotations

import hashlib
import json
import struct

import numpy as np

MAGIC_V1, MAGIC_V2 = b"PICO", b"PIC2"
MAX_HEADER, MAX_DIM = 65536, 1 << 16
DTYPE_BYTES = {"i8": 1.0, "i4": 0.5, "f16": 2.0, "f32": 4.0}
GRU_TENSORS = ("w_ih", "w_hh", "b_ih", "b_hh", "head_w", "head_b")


class PicoFormatError(ValueError):
    pass


# ---------------------------------------------------------------- quantisation helpers
def qmax_for(bits: int) -> int:
    if bits not in (2, 3, 4, 8):
        raise ValueError(f"unsupported bit width {bits}")
    return (1 << (bits - 1)) - 1


def quant_rows(w: np.ndarray, bits: int):
    """Per-row symmetric quantisation. Scale stored as f16; integer codes computed against the f16-rounded scale
    so that dequantisation in any runtime reproduces exactly code * f32(f16(scale))."""
    w = np.asarray(w, np.float32)
    qm = qmax_for(bits)
    s = (np.abs(w).max(1) / qm).astype(np.float32)
    s = np.where(s == 0, 1.0, s).astype(np.float16)
    sf = s.astype(np.float32)
    q = np.clip(np.round(w / sf[:, None]), -qm, qm).astype(np.int8)
    return q, s


def dequant(q, s):
    return q.astype(np.float32) * s.astype(np.float32)[:, None]


def fake_quant(w: np.ndarray, bits: int | None):
    if bits is None or bits >= 32:
        return np.asarray(w, np.float32)
    if bits == 16:
        return np.asarray(w, np.float32).astype(np.float16).astype(np.float32)
    q, s = quant_rows(w, bits)
    return dequant(q, s)


def pack_i4(q):
    v = (q.ravel().astype(np.int16) & 0x0F).astype(np.uint8)
    if v.size % 2:
        v = np.append(v, np.uint8(0))
    return (v[0::2] | (v[1::2] << 4)).tobytes()


def unpack_i4(buf, n):
    b = np.frombuffer(buf, np.uint8)
    lo = (b & 0x0F).astype(np.int8)
    hi = (b >> 4).astype(np.int8)
    v = np.empty(b.size * 2, np.int8)
    v[0::2] = lo
    v[1::2] = hi
    v[v > 7] -= 16
    return v[:n]


def pack_bits(q, bits):
    v = (q.ravel().astype(np.int64) & ((1 << bits) - 1)).astype(np.uint64)
    nbits = v.size * bits
    out = np.zeros((nbits + 7) // 8, np.uint8)
    pos = np.arange(v.size, dtype=np.int64) * bits
    for k in range(bits):
        bit = ((v >> np.uint64(k)) & np.uint64(1)).astype(np.uint8)
        p = pos + k
        np.bitwise_or.at(out, p >> 3, (bit << (p & 7)).astype(np.uint8))
    return out.tobytes()


def unpack_bits(buf, n, bits):
    b = np.frombuffer(buf, np.uint8)
    pos = np.arange(n, dtype=np.int64) * bits
    v = np.zeros(n, np.int64)
    for k in range(bits):
        p = pos + k
        v |= ((b[p >> 3] >> (p & 7)) & 1).astype(np.int64) << k
    sign = 1 << (bits - 1)
    v = np.where(v >= sign, v - (1 << bits), v)
    return v.astype(np.int8)


# ---------------------------------------------------------------- v1
def parse_v1(data: bytes, verify=True):
    if len(data) < 12 + 32:
        raise PicoFormatError("file too small")
    magic, ver, flags, hlen = struct.unpack_from("<4sHHI", data, 0)
    if magic != MAGIC_V1:
        raise PicoFormatError("bad magic")
    if ver != 1:
        raise PicoFormatError(f"unsupported version {ver}")
    if hlen > MAX_HEADER or 12 + hlen > len(data) - 32:
        raise PicoFormatError("bad header length")
    if verify and hashlib.sha256(data[:-32]).digest() != data[-32:]:
        raise PicoFormatError("checksum mismatch")
    try:
        hdr = json.loads(data[12:12 + hlen].decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        raise PicoFormatError(f"bad header json: {e}")
    if not isinstance(hdr, dict) or not isinstance(hdr.get("tensors", []), list):
        raise PicoFormatError("bad header structure")
    p0 = (12 + hlen + 7) // 8 * 8
    plen = len(data) - 32 - p0
    if plen < 0:
        raise PicoFormatError("bad payload")
    tensors = {}
    for t in hdr.get("tensors", []):
        try:
            shape, dt, o, nb = t["shape"], t["dtype"], t["offset"], t["nbytes"]
        except (KeyError, TypeError):
            raise PicoFormatError("bad tensor entry")
        if dt not in DTYPE_BYTES or not isinstance(shape, list) or len(shape) != 2 or not all(
                isinstance(d, int) and 0 < d <= MAX_DIM for d in shape):
            raise PicoFormatError(f"bad tensor spec {t.get('name')}")
        n = shape[0] * shape[1]
        need = int(np.ceil(n * DTYPE_BYTES[dt]))
        if not isinstance(o, int) or not isinstance(nb, int) or nb != need or o < 0 or o + nb > plen:
            raise PicoFormatError(f"bad offset/size for {t.get('name')}")
        raw = data[p0 + o:p0 + o + nb]
        if dt == "f32":
            w = np.frombuffer(raw, "<f4").astype(np.float32)
        elif dt == "f16":
            w = np.frombuffer(raw, "<f2").astype(np.float32)
        else:
            q = np.frombuffer(raw, np.int8) if dt == "i8" else unpack_i4(raw, n)
            s = t.get("scale")
            if not isinstance(s, dict) or s.get("nbytes") != 2 * shape[0] or not isinstance(s.get("offset"), int) \
                    or s["offset"] < 0 or s["offset"] + s["nbytes"] > plen:
                raise PicoFormatError(f"bad scale for {t.get('name')}")
            sc = np.frombuffer(data[p0 + s["offset"]:p0 + s["offset"] + s["nbytes"]], "<f2").astype(np.float32)
            w = (q.astype(np.float32).reshape(shape) * sc[:, None]).ravel()
        tensors[t["name"]] = w.reshape(shape)
    return hdr, tensors


def write_v1(tensors: dict, cfg: dict, bits=4, bias_dtype="f16", head_bits=None, meta=None, bits_map=None) -> bytes:
    """Deterministic v1 writer. Weight matrices quantised to i4/i8 (or kept f32/f16); biases f16 or f32.
    bits_map optionally overrides precision per tensor: {"w_ih": 4, "head_w": 8, "b_ih": "f32", ...}."""
    payload = bytearray()
    entries = []

    def add(b):
        o = len(payload)
        payload.extend(b)
        while len(payload) % 4:
            payload.append(0)
        return o

    bits_map = dict(bits_map or {})
    for name in GRU_TENSORS:
        w = np.ascontiguousarray(tensors[name], np.float32)
        if w.ndim == 1:
            w = w[None]
        is_bias = name.startswith("b_") or name == "head_b"
        spec = bits_map.get(name, (bias_dtype if is_bias else (head_bits if name == "head_w" and head_bits else bits)))
        if spec in ("f32", 32):
            e = {"name": name, "dtype": "f32", "shape": list(w.shape)}
            raw = w.astype("<f4").tobytes()
        elif spec in ("f16", 16):
            e = {"name": name, "dtype": "f16", "shape": list(w.shape)}
            raw = w.astype("<f2").tobytes()
        elif spec in (4, 8):
            q, s = quant_rows(w, spec)
            raw = q.tobytes() if spec == 8 else pack_i4(q)
            e = {"name": name, "dtype": "i8" if spec == 8 else "i4", "shape": list(w.shape)}
            e["scale"] = {"offset": add(s.astype("<f2").tobytes()), "nbytes": 2 * w.shape[0]}
        else:
            raise ValueError(f"v1 cannot store {name} as {spec}")
        e["offset"] = add(raw)
        e["nbytes"] = len(raw)
        entries.append(e)
    hdr = json.dumps({"model": cfg, "tensors": entries, "meta": meta or {}}, separators=(",", ":"),
                     sort_keys=True).encode()
    head = struct.pack("<4sHHI", MAGIC_V1, 1, 0, len(hdr)) + hdr
    head += b"\0" * ((-len(head)) % 8)
    body = head + bytes(payload)
    return body + hashlib.sha256(body).digest()


# ---------------------------------------------------------------- v2
V2_DESC = struct.Struct("<BBHH")
V2_HEAD = struct.Struct("<4sBBHHHBBH")
V2_DTYPES = (2, 3, 4, 8, 16, 32)


def write_v2(tensors: dict, hidden: int, bits_map: dict, in_dim=55, out_dim=4) -> bytes:
    """bits_map: tensor name -> one of 2,3,4,8 (quantised) / 16 (f16) / 32 (f32)."""
    descs, payload = [], bytearray()
    for tid, name in enumerate(GRU_TENSORS):
        w = np.ascontiguousarray(tensors[name], np.float32)
        if w.ndim == 1:
            w = w[None]
        code = int(bits_map[name])
        if code not in V2_DTYPES:
            raise ValueError(code)
        if code == 32:
            payload += w.astype("<f4").tobytes()
        elif code == 16:
            payload += w.astype("<f2").tobytes()
        else:
            q, s = quant_rows(w, code)
            payload += s.astype("<f2").tobytes()
            payload += pack_i4(q) if code == 4 else (q.tobytes() if code == 8 else pack_bits(q, code))
        descs.append(V2_DESC.pack(tid, code, w.shape[0], w.shape[1]))
    head = V2_HEAD.pack(MAGIC_V2, 2, 0, in_dim, hidden, out_dim, len(descs), 0, 0) + b"".join(descs)
    body = head + bytes(payload)
    return body + hashlib.sha256(body).digest()[:8]


def _v2_nbytes(code, rows, cols):
    n = rows * cols
    if code == 32:
        return 4 * n
    if code == 16:
        return 2 * n
    return 2 * rows + (n * code + 7) // 8


def parse_v2(data: bytes, verify=True):
    if len(data) < V2_HEAD.size + 8:
        raise PicoFormatError("file too small")
    magic, ver, kind, in_dim, hidden, out_dim, nt, flags, _ = V2_HEAD.unpack_from(data, 0)
    if magic != MAGIC_V2:
        raise PicoFormatError("bad magic")
    if ver != 2:
        raise PicoFormatError(f"unsupported version {ver}")
    if kind != 0 or flags != 0:
        raise PicoFormatError("unsupported kind/flags")
    if nt != 6 or not (0 < in_dim <= 4096 and 0 < hidden <= 4096 and 0 < out_dim <= 256):
        raise PicoFormatError("bad dims")
    if verify and hashlib.sha256(data[:-8]).digest()[:8] != data[-8:]:
        raise PicoFormatError("checksum mismatch")
    H = hidden
    expect = {"w_ih": (3 * H, in_dim), "w_hh": (3 * H, H), "b_ih": (1, 3 * H), "b_hh": (1, 3 * H),
              "head_w": (out_dim, H), "head_b": (1, out_dim)}
    off = V2_HEAD.size + nt * V2_DESC.size
    end = len(data) - 8
    if off > end:
        raise PicoFormatError("truncated descriptors")
    tensors, codes = {}, {}
    for k in range(nt):
        tid, code, rows, cols = V2_DESC.unpack_from(data, V2_HEAD.size + k * V2_DESC.size)
        if tid != k or code not in V2_DTYPES:
            raise PicoFormatError("bad descriptor")
        name = GRU_TENSORS[tid]
        if (rows, cols) != expect[name]:
            raise PicoFormatError(f"bad shape for {name}")
        nb = _v2_nbytes(code, rows, cols)
        if off + nb > end:
            raise PicoFormatError(f"truncated tensor {name}")
        raw = data[off:off + nb]
        off += nb
        n = rows * cols
        if code == 32:
            w = np.frombuffer(raw, "<f4").astype(np.float32)
        elif code == 16:
            w = np.frombuffer(raw, "<f2").astype(np.float32)
        else:
            sc = np.frombuffer(raw[:2 * rows], "<f2").astype(np.float32)
            body = raw[2 * rows:]
            q = unpack_i4(body, n) if code == 4 else (np.frombuffer(body, np.int8) if code == 8 else unpack_bits(body, n, code))
            w = (q.astype(np.float32).reshape(rows, cols) * sc[:, None]).ravel()
        tensors[name] = w.reshape(rows, cols)
        codes[name] = code
    if off != end:
        raise PicoFormatError("trailing bytes")
    hdr = {"model": {"kind": "gru", "in_dim": in_dim, "hidden": hidden, "out_dim": out_dim}, "v2_codes": codes,
           "format": "pico v2"}
    return hdr, tensors


# ---------------------------------------------------------------- generic
def parse(data: bytes, verify=True):
    if data[:4] == MAGIC_V1:
        hdr, t = parse_v1(data, verify)
        hdr.setdefault("format", "pico v1")
        return hdr, t
    if data[:4] == MAGIC_V2:
        return parse_v2(data, verify)
    raise PicoFormatError("bad magic")


def load(path, verify=True):
    with open(path, "rb") as f:
        return parse(f.read(), verify)


def sha256_file(path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def param_count(tensors: dict) -> int:
    return int(sum(np.asarray(v).size for v in tensors.values()))


def size_breakdown(data: bytes) -> dict:
    """Byte accounting of a container: header/descriptors, per-tensor data, scales, padding, checksum."""
    if data[:4] == MAGIC_V1:
        hlen = struct.unpack_from("<I", data, 8)[0]
        hdr = json.loads(data[12:12 + hlen])
        p0 = (12 + hlen + 7) // 8 * 8
        tens = {t["name"]: {"dtype": t["dtype"], "shape": t["shape"], "data": t["nbytes"],
                            "scales": t.get("scale", {}).get("nbytes", 0)} for t in hdr["tensors"]}
        used = sum(v["data"] + v["scales"] for v in tens.values())
        plen = len(data) - 32 - p0
        return {"format": "pico v1", "total": len(data), "fixed_header": 12, "json_header": hlen,
                "header_padding": p0 - 12 - hlen, "tensor_data": sum(v["data"] for v in tens.values()),
                "scales": sum(v["scales"] for v in tens.values()), "payload_alignment_padding": plen - used,
                "checksum": 32, "tensors": tens}
    hdr, _ = parse_v2(data, verify=False)
    nt = 6
    tens = {}
    for k in range(nt):
        tid, code, rows, cols = V2_DESC.unpack_from(data, V2_HEAD.size + k * V2_DESC.size)
        nb = _v2_nbytes(code, rows, cols)
        sc = 2 * rows if code in (2, 3, 4, 8) else 0
        tens[GRU_TENSORS[tid]] = {"dtype": code, "shape": [rows, cols], "data": nb - sc, "scales": sc}
    return {"format": "pico v2", "total": len(data), "fixed_header": V2_HEAD.size, "descriptors": nt * V2_DESC.size,
            "tensor_data": sum(v["data"] for v in tens.values()), "scales": sum(v["scales"] for v in tens.values()),
            "checksum": 8, "tensors": tens}
