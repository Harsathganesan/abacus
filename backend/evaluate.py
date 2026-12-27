"""Per-digit and complete-answer accuracy on drawn photographs."""
import json
import time

import numpy as np

import reader
import synth

CONDITIONS = ("normal", "tilted", "dim", "noisy", "blurred", "hand",
              "glare", "pale")


def run(method, condition, count=200, first_seed=1000):
    rng = np.random.default_rng(42)
    values = rng.integers(0, 1000, count)
    accepted = digits_ok = complete = wrong = 0
    start = time.perf_counter()
    for i, value in enumerate(values):
        img = synth.photograph(int(value), seed=first_seed + i, condition=condition)
        try:
            shown = method(img)
        except reader.Unreadable:
            continue
        truth = [int(c) for c in "%03d" % value]
        accepted += 1
        digits_ok += sum(a == b for a, b in zip(shown, truth))
        complete += shown == truth
        wrong += shown != truth
    return {"count": count, "accepted": accepted, "rejected": count - accepted,
            "digit_accuracy": digits_ok / (3 * accepted) if accepted else None,
            "complete_of_all": complete / count, "wrong_accepted": wrong,
            "milliseconds": 1000 * (time.perf_counter() - start) / count}


if __name__ == "__main__":
    methods = {"Fixed rectangle": reader.read_fixed, "Frame detection": reader.read}
    result = {c: {m: run(f, c) for m, f in methods.items()} for c in CONDITIONS}
    with open("evaluation.json", "w") as f:
        json.dump(result, f, indent=1)
    for c, group in result.items():
        for m, r in group.items():
            print(c, m, r)
