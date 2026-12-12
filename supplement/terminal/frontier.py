"""Exact scalar minimax reports for a fixed rational polyhedral observation relation."""
import argparse
from bisect import bisect_left
from fractions import Fraction
import json
from pathlib import Path
from z3 import And, FreshReal, Optimize, Or, Q, Solver, sat, unsat


def fraction(model_number):
    return Fraction(str(model_number))


def exact(x):
    f = Fraction(x)
    return Q(f.numerator, f.denominator)


def fiber(relation, dimension):
    z = [FreshReal("obs") for _ in range(dimension)]
    low, high = FreshReal("low"), FreshReal("high")
    return low, high, And(relation(z, low), relation(z, high), low <= high)


def optimize(constraints, target, maximize):
    solver = Optimize()
    solver.add(*constraints)
    objective = solver.maximize(target) if maximize else solver.minimize(target)
    if solver.check() != sat:
        raise ValueError("Expected a nonempty compact rational polytope")
    return fraction(objective.value())


def check_status(constraints, expected, label):
    solver = Solver()
    solver.add(*constraints)
    actual = solver.check()
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, got {actual}")


def design(relation, dimension, labels):
    """relation(z,y) describes a nonempty compact convex rational polytope."""
    if labels < 1:
        raise ValueError("A report needs at least one label")
    delta = FreshReal("edge")
    chain = [fiber(relation, dimension) for _ in range(labels + 1)]
    edges = [right[1] - left[0] for left, right in zip(chain, chain[1:])]
    constraints = [row[2] for row in chain]
    radius = optimize(constraints + [delta <= d for d in edges], delta, True) / 2
    e = exact(radius)
    check_status(constraints + [d >= 2*e for d in edges], sat, "attained chain")
    check_status(constraints + [d > 2*e for d in edges], unsat, "larger chain")
    low, high, feasible = fiber(relation, dimension)
    centers = []
    remaining = [feasible]
    for _ in range(labels):
        c = optimize(remaining, low + e, False)
        centers.append(c)
        threshold = exact(c) + e
        solver = Solver()
        solver.add(feasible, high > threshold)
        status = solver.check()
        if status == unsat:
            break
        if status != sat:
            raise ValueError(f"Unresolved remaining fiber: {status}")
        remaining = [feasible, high >= threshold]
    misses = [Or(exact(c) < high-e, exact(c) > low+e) for c in centers]
    check_status([feasible, *misses], unsat, "uncovered transcript")
    return radius, centers


def gain(r):
    return lambda z, y: And(z[0] >= 0, z[0] <= 1, y >= exact(r)*z[0], y <= z[0])


def additive(z, y):
    return And(y >= 0, y <= 1, z[0] >= 0, z[0] <= 1,
               y-z[0] <= exact("1/5"), z[0]-y <= exact("1/5"))


def thermal(z, y):
    left, right = z
    middle = 4*y-left-2*right
    return And(left >= -1, left <= 1, right >= -1, right <= 1,
               middle >= -1, middle <= 1, middle-left <= exact("1/4"),
               left-middle <= exact("1/4"), middle-right <= exact("1/2"),
               right-middle <= exact("1/2"))


def thermal_report(left, right, labels=4):
    x, z = Fraction(left), Fraction(right)
    lower = max(-1, x-Fraction(1, 4), z-Fraction(1, 2))
    upper = min(1, x+Fraction(1, 4), z+Fraction(1, 2))
    if abs(x) > 1 or abs(z) > 1 or lower > upper:
        raise ValueError("No admissible field has these endpoint loads")
    rows = json.loads(Path(__file__).with_name("results.json").read_text())
    row = next(r for r in rows if r["model"] == "correlated_loads" and r["labels"] == labels)
    centers = list(map(Fraction, row["centers"]))
    radius = Fraction(row["radius"])
    lo = (x + lower + 2*z) / 4
    hi = (x + upper + 2*z) / 4
    index = bisect_left(centers, hi-radius)
    if index == len(centers) or centers[index] > lo+radius:
        raise ValueError("Codebook has no valid reconstruction")
    return dict(label=index, reconstruction=str(centers[index]), output_range=[str(lo), str(hi)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thermal", nargs=2, metavar=("LEFT", "RIGHT"))
    args = parser.parse_args()
    if args.thermal:
        print(json.dumps(thermal_report(*args.thermal)))
        return
    rows = []
    for name, relation, dim, ks in [
        ("uncertain_gain", gain(Fraction(1, 2)), 1, [1, 2, 3, 4, 5, 6, 8, 11, 16]),
        ("additive_sensor", additive, 1, [1, 2, 3, 4, 5, 6, 8]),
        ("correlated_loads", thermal, 2, [1, 2, 3, 4, 8])
    ]:
        for k in ks:
            error, centers = design(relation, dim, k)
            if name == "uncertain_gain" and error != Fraction(2**k, 4*(2**k-1)):
                raise ValueError("Disagreement with the Lean theorem")
            if name == "additive_sensor" and error != Fraction(1, 5) + Fraction(3, 10*k):
                raise ValueError("Disagreement with the bounded additive error formula")
            rows.append(dict(model=name, labels=k, radius=str(error), centers=list(map(str,centers))))
    low, high, feasible = fiber(gain(Fraction(1, 2)), 1)
    check_status([feasible, high-exact("1/3") > exact("1/3"),
                  low+exact("1/3") < exact("3/4")], sat, "perturbed last center")
    path = Path(__file__).with_name("results.json")
    path.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"{len(rows)} exact terminal designs, with chain attainment, strict optimality and coverage checks")


if __name__ == "__main__":
    main()
