"""Deduplication store: membership verdict accuracy against filter bytes.

Every case builds the model, serializes it, restores it from those bytes and
only then scores the queries, so both objectives are measured on the shipped
snapshot and never on in-process state.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import seenfilter as mod

QUALITY_MIN = 0.88
SIZE_MAX = 4200


def make_workload(seed=1, entries=1200, queries=600, style=0, duplicates=1,
                  empty=False):
    rnd = random.Random(seed)
    if style == 0:
        seen = ["user-%06d" % index for index in range(entries)]
        fresh = ["user-%06d" % (index + entries + 7) for index in range(queries // 2)]
    elif style == 1:
        seen = ["sess_%08x" % (index * 2654435761 % 4294967296) for index in range(entries)]
        fresh = ["sess_%08x" % ((index + 991) * 40503 % 4294967296)
                 for index in range(queries // 2)]
    else:
        seen = ["dev:%d:%d" % (index % 97, index // 97) for index in range(entries)]
        fresh = ["dev:%d:%d" % (index % 101 + 500, index // 101 + 5000)
                 for index in range(queries // 2)]
    rows = [] if empty else list(seen)
    if duplicates > 1:
        rows = rows * duplicates
    positives = rnd.sample(seen, min(len(seen), queries // 2))
    asked = list(positives) + list(fresh)
    truth = [1] * len(positives) + [0] * len(fresh)
    order = list(range(len(asked)))
    rnd.shuffle(order)
    asked = [asked[index] for index in order]
    truth = [truth[index] for index in order]
    return {"samples": rows, "queries": asked, "truth": truth}


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if pred == want)
    return hits / float(len(truth)) if truth else 0.0


CASES = [
    dict(seed=1401, entries=1200),
    dict(seed=1402, entries=600, style=1),
    dict(seed=1403, entries=2400, style=2, duplicates=2),
    dict(seed=1404, entries=300),
    dict(seed=1405, entries=1800, queries=500),
]


def check_preds(preds, workload):
    for pred in preds:
        assert pred in (0, 1)


def measure(**options):
    workload = make_workload(**options)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(**options):
    quality, size = measure(**options)
    assert quality >= QUALITY_MIN, "quality %.4f below %.4f" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %d above %d" % (size, SIZE_MAX)


def accepted(quality, size):
    return quality >= QUALITY_MIN and size <= SIZE_MAX


def test_baseline_seen_set():
    assert_balanced(**CASES[0])


def test_small_seen_set():
    assert_balanced(**CASES[1])


def test_large_seen_set_with_duplicates():
    assert_balanced(**CASES[2])


def test_tiny_seen_set():
    assert_balanced(**CASES[3])


def test_roundtrip_is_deterministic():
    workload = make_workload(**CASES[4])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    assert data == mod.serialize(mod.fit(workload["samples"]))
    restored = mod.deserialize(data)
    assert mod.score(restored, workload["queries"]) == mod.score(model, workload["queries"])
    quality = quality_of(mod.score(restored, workload["queries"]), workload["truth"])
    assert quality >= QUALITY_MIN
    assert len(data) <= SIZE_MAX
