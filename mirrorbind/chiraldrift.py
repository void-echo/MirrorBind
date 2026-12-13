"""Vote on anonymous inputs before joining experimental activity labels."""

import argparse
import json
from fractions import Fraction
from math import comb
from pathlib import Path


def retention(expected, observed, per_center=False):
    """Count retained assigned centers or require all centers. Use aligned CIP order."""
    if not expected or "?" in expected or not observed:
        raise ValueError("Specify assigned reference centers and at least one sample")
    if any(len(row) != len(expected) for row in observed):
        raise ValueError("Align centers to the input, using ? for an unassigned prediction")
    retained = [sum(a == b for a, b in zip(expected, row)) for row in observed]
    return Fraction(sum(retained) if per_center else retained.count(len(expected)), len(retained))


def vote(scores):
    """Sum one A-minus-B retention difference per model. Exact ties abstain."""
    if not scores:
        raise ValueError("At least one architecture is required")
    total = sum(Fraction(str(v)) for v in scores.values())
    return {"score": float(total), "choice": "A" if total > 0 else "B" if total < 0 else None}


def chiral_drift(expected_a, expected_b, models, per_center=False):
    """Each model maps A and B to unsteered sample calls, e.g. {"A":["R"],"B":["R"]}."""
    if len(expected_a) != len(expected_b):
        raise ValueError("Inputs must have the same number of assigned centers")
    differences = {
        name: retention(expected_a, m["A"], per_center) - retention(expected_b, m["B"], per_center)
        for name, m in models.items()
    }
    return vote(differences)


def benchmark(path, convention):
    """Recount archived model differences expressed in eutomer-first order."""
    rows = json.loads(path.read_text())["pairs"]
    predictions = [vote(row[convention])["choice"] for row in rows]
    wins, losses = predictions.count("A"), predictions.count("B")
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return dict(wins=wins, losses=losses, ties=len(rows) - n, p_exact_two_sided=p)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, nargs="?", help="Anonymous reference and sample calls in JSON")
    p.add_argument("--per-center", action="store_true")
    args = p.parse_args()
    if args.input:
        data = json.loads(args.input.read_text())
        answer = chiral_drift(data["A"], data["B"], data["models"], args.per_center)
    else:
        path = Path(__file__).resolve().parents[1] / "results" / "core51_six_architectures.json"
        answer = {c: benchmark(path, c) for c in ("native", "single_sample")}
    print(json.dumps(answer, indent=2))


if __name__ == "__main__":
    main()
