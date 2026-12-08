"""Benchmark for the seen-set membership filter."""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import seenfilter as mod

QUALITY_MIN = 0.88
SIZE_MAX = 4200


def build(scale):
    if scale == "small":
        seed, entries, queries = 971, 400, 300
    else:
        seed, entries, queries = 972, 3500, 600
    rnd = random.Random(seed)
    seen = ["acct-%07d" % index for index in range(entries)]
    fresh = ["acct-%07d" % (index + entries + 13) for index in range(queries // 2)]
    positives = rnd.sample(seen, min(len(seen), queries // 2))
    asked = list(positives) + list(fresh)
    truth = [1] * len(positives) + [0] * len(fresh)
    order = list(range(len(asked)))
    rnd.shuffle(order)
    return list(seen), [asked[index] for index in order], [truth[index] for index in order]


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if pred == want)
    return hits / float(len(truth)) if truth else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    for scale in scales:
        samples, queries, truth = build(scale)
        model = mod.fit(samples)
        data = mod.serialize(model)
        restored = mod.deserialize(data)
        preds = mod.score(restored, queries)
        quality = quality_of(preds, truth)
        status = "PASS" if quality >= QUALITY_MIN and len(data) <= SIZE_MAX else "FAIL"
        print("scale=%-5s samples=%-4d queries=%-3d quality=%.4f size=%d "
              "quality_min=%.2f size_max=%d -> %s"
              % (scale, len(samples), len(queries), quality, len(data),
                 QUALITY_MIN, SIZE_MAX, status))


if __name__ == "__main__":
    main()
