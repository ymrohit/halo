"""Reversible byte-exact XOR patch. Encoding streams 1 MiB windows per tensor."""

from dataclasses import dataclass
import hashlib
import struct
import numpy as np
import torch
import triton
import triton.language as tl

# Little endian, versioned fixed header: magic, nbytes, grouped/dense flag, changed groups,
# changed values, regular and peer SHA256. Sparse payload is three u32 arrays and packed XOR bytes.
HEADER = struct.Struct("<8sQBIQ32s32s")
MAGIC = b"HALOXOR1"


@triton.jit(do_not_specialize=["NT", "N"])
def _sparse_xor(W, IDX, MASK, START, DATA, NT, N, BL: tl.constexpr):
    lane = tl.program_id(0).to(tl.int64) * BL + tl.arange(0, BL)
    group = lane // 32
    bit = (lane % 32).to(tl.uint32)
    tile = tl.load(IDX + group, mask=group < NT, other=0).to(tl.int64)
    mask = tl.load(MASK + group, mask=group < NT, other=0).to(tl.uint32)
    start = tl.load(START + group, mask=group < NT, other=0).to(tl.uint32)
    flag = tl.full((BL,), 1, tl.uint32) << bit
    prior = mask & (flag - 1)
    rank = tl.inline_asm_elementwise(
        "popc.b32 $0, $1;",
        constraints="=r,r",
        args=[prior],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    pos = tile * 32 + bit
    live = (group < NT) & ((mask & flag) != 0) & (pos < N)
    value = tl.load(W + pos, mask=live, other=0)
    delta = tl.load(DATA + start.to(tl.int64) + rank.to(tl.int64), mask=live, other=0)
    tl.store(W + pos, value ^ delta, mask=live)


@triton.jit(do_not_specialize=["N"])
def _dense_xor(W, D, N, BL: tl.constexpr):
    off = tl.program_id(0).to(tl.int64) * BL + tl.arange(0, BL)
    curr = tl.load(W + off, mask=off < N, other=0)
    xor = tl.load(D + off, mask=off < N, other=0)
    tl.store(W + off, curr ^ xor, mask=off < N)


@dataclass
class Encoded:
    n: int
    groups: int
    nonzero: int
    mode: int
    a: bytes
    b: bytes
    payload: bytes

    def dump(self):
        return (
            HEADER.pack(
                MAGIC, self.n, self.mode, self.groups, self.nonzero, self.a, self.b
            )
            + self.payload
        )

    @staticmethod
    def load(blob):
        magic, n, mode, groups, nz, a, b = HEADER.unpack_from(blob)
        if (
            magic != MAGIC
            or mode not in (0, 1)
            or len(blob) - HEADER.size != (groups * 12 + nz if mode == 0 else n)
        ):
            raise ValueError("Invalid XOR checkpoint patch")
        return Encoded(n, groups, nz, mode, a, b, blob[HEADER.size :])

    def upload(self):
        def tensor(raw, dt):
            return torch.from_numpy(np.frombuffer(raw, dtype=dt).copy()).to("cuda")

        if self.mode:
            return DevicePatch(
                self.n, self.groups, self.mode, [tensor(self.payload, "u1")]
            )
        fields = []
        at = 0
        for part in range(3):
            fields.append(tensor(self.payload[at : at + self.groups * 4], "<u4"))
            at += self.groups * 4
        fields.append(tensor(self.payload[at:], "u1"))
        return DevicePatch(self.n, self.groups, self.mode, fields)


@dataclass
class DevicePatch:
    n: int
    groups: int
    mode: int
    arrays: list

    def apply(self, weight):
        if (
            not weight.is_cuda
            or not weight.is_contiguous()
            or weight.dtype != torch.uint8
            or weight.numel() != self.n
        ):
            raise ValueError(
                "Expected a contiguous CUDA byte view of the correct length"
            )
        if self.mode:
            _dense_xor[(triton.cdiv(self.n, 512),)](weight, self.arrays[0], self.n, 512)
        elif self.groups:
            _sparse_xor[(triton.cdiv(self.groups * 32, 256),)](
                weight, *self.arrays, self.groups, self.n, 256
            )

    def device_bytes(self):
        return sum(x.numel() * x.element_size() for x in self.arrays)


def encode(a, b, window=1 << 20):
    """Bounds temporary dense XOR/mask arrays by window. The representation can be held on host or GPU."""
    a = np.asarray(a, dtype=np.uint8).reshape(-1)
    b = np.asarray(b, dtype=np.uint8).reshape(-1)
    if len(a) != len(b) or window % 32 or not 32 <= window or len(a) >= 2**32:
        raise ValueError("Incompatible lengths/window; split tensors >=4GiB")
    n = len(a)
    nz = 0
    tiles = 0
    fields = [bytearray() for _ in range(4)]
    for at in range(0, n, window):
        x = np.bitwise_xor(a[at : at + window], b[at : at + window])
        live = x != 0
        mask_input = np.pad(live, (0, (-len(x)) % 32)).reshape(-1, 32)
        masks = np.packbits(mask_input, axis=1, bitorder="little").view("<u4").ravel()
        chosen = np.flatnonzero(masks)
        ids = (chosen + at // 32).astype("<u4")
        lens = mask_input[chosen].sum(axis=1, dtype=np.uint32)
        starts = (nz + np.cumsum(lens, dtype=np.uint32) - lens).astype("<u4")
        values = x[live]
        for dest, arr in zip(fields, [ids, masks[chosen], starts, values]):
            dest.extend(arr.tobytes())
        nz += len(values)
        tiles += len(chosen)
    da = hashlib.sha256(a).digest()
    db = hashlib.sha256(b).digest()
    if (tiles * 12 + nz) >= n and n:
        # Fall back on dense XOR where metadata fails to save space.
        del fields
        payload = bytearray()
        for at in range(0, n, window):
            payload.extend(
                np.bitwise_xor(a[at : at + window], b[at : at + window]).tobytes()
            )
        return Encoded(n, 0, nz, 1, da, db, bytes(payload))
    return Encoded(n, tiles, nz, 0, da, db, b"".join(fields))
