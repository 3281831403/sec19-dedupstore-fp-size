"""Seen-set membership filter (initial implementation).

The store keeps a very small fixed bit array and turns every identifier into a
couple of positions in it.  A tiny array keeps the snapshot almost free, and
the digest based positions spread the identifiers over the array.
"""

import hashlib
import struct

MAGIC = b"SF2"
BITS = 512
HASHES = 2


def _positions(text):
    digest = hashlib.sha256(str(text).encode("utf-8")).digest()
    return [int.from_bytes(digest[4 * index:4 * (index + 1)], "big") % BITS
            for index in range(HASHES)]


def fit(samples):
    bits = bytearray(BITS // 8)
    for raw in samples:
        for position in _positions(raw):
            bits[position >> 3] |= 1 << (position & 7)
    return {"bits": bytes(bits), "bits_count": BITS, "hashes": HASHES}


def score(model, queries):
    bits = model.get("bits", b"")
    out = []
    for raw in queries:
        hit = 1
        for position in _positions(raw):
            if not bits[position >> 3] & (1 << (position & 7)):
                hit = 0
                break
        out.append(hit)
    return out


def serialize(model):
    return (MAGIC + struct.pack(">HI", int(model.get("bits_count", BITS)),
                                int(model.get("hashes", HASHES)))
            + bytes(model.get("bits", b"")))


def deserialize(data):
    bits_count, hashes = struct.unpack(">HI", data[3:9])
    return {"bits": data[9:], "bits_count": int(bits_count), "hashes": int(hashes)}
