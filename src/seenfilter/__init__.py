"""Seen-set membership filter trading verdict accuracy against snapshot bytes.

The whole 4200-byte budget is used as one fixed Bloom filter bit array: a
larger board is the only reliable way to push the false-positive rate down as
the seen list grows (the list can multiply several times a day while the board
cannot).  The number of digests per identifier is chosen from the count of
distinct names so every workload size lands near the optimum
``k = (m/n) * ln 2`` instead of over- or under-saturating the same board.

Identifiers are hashed verbatim as UTF-8, so purely numeric names and names
with arbitrary prefixes/suffixes all take the same code path -- no format
parsing means no format can force every verdict wrong.  Positions come from
double hashing of one deterministic SHA-256 digest (no randomness, no external
state), so rebuilding the same sample list yields byte-identical snapshots and
identical verdicts.
"""

import hashlib
import math
import struct

MAGIC = b"SF2"

# 9-byte header: MAGIC(3) + bits_count as >I(4) + hashes as >H(2).
HEADER = struct.Struct(">3sIH")
# Fill the budget: 4191 bytes of bits + 9-byte header == 4200 bytes exactly.
BITS = (4200 - HEADER.size) * 8
# More digests than this never pay for themselves at the supported scales.
MAX_HASHES = 16


def _digest_words(text):
    """Two independent 32-bit words from one deterministic SHA-256 digest."""
    digest = hashlib.sha256(str(text).encode("utf-8")).digest()
    h1 = int.from_bytes(digest[0:4], "big")
    h2 = int.from_bytes(digest[4:8], "big")
    return h1, h2


def _positions(text, hashes, bits_count):
    """Double hashing: g_i(x) = (h1 + i*h2) mod m, i = 0 .. hashes-1."""
    h1, h2 = _digest_words(text)
    step = h2 or 1
    position = h1
    for _ in range(hashes):
        yield position % bits_count
        position += step


def _optimal_hashes(unique_count, bits_count):
    if unique_count <= 0:
        return 1
    hashes = int(round((bits_count / unique_count) * math.log(2.0)))
    return max(1, min(MAX_HASHES, hashes))


def fit(samples):
    unique = set(samples)
    hashes = _optimal_hashes(len(unique), BITS)
    bits = bytearray(BITS // 8)
    for raw in unique:
        for position in _positions(raw, hashes, BITS):
            bits[position >> 3] |= 1 << (position & 7)
    return {"bits": bytes(bits), "bits_count": BITS, "hashes": hashes}


def score(model, queries):
    bits = model.get("bits", b"")
    bits_count = int(model.get("bits_count", BITS))
    hashes = int(model.get("hashes", 1))
    out = []
    for raw in queries:
        hit = 1
        for position in _positions(raw, hashes, bits_count):
            if not bits[position >> 3] & (1 << (position & 7)):
                hit = 0
                break
        out.append(hit)
    return out


def serialize(model):
    return HEADER.pack(MAGIC,
                       int(model.get("bits_count", BITS)),
                       int(model.get("hashes", 1))) + bytes(model.get("bits", b""))


def deserialize(data):
    magic, bits_count, hashes = HEADER.unpack(data[:HEADER.size])
    if magic != MAGIC:
        raise ValueError("bad seenfilter snapshot magic: %r" % magic)
    return {"bits": data[HEADER.size:],
            "bits_count": int(bits_count),
            "hashes": int(hashes)}
