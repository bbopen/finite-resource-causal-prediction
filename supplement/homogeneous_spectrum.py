"""Exact symbol and finite interior Rayleigh checks for homogeneous projected chains.

The paper handles all heterogeneous coefficients and boundaries by a Loewner
comparison. These checks reproduce the symbol extrema, verify the sharp
spectral bounds on small heterogeneous chains, and evaluate rounded constants.
"""
from fractions import Fraction
from itertools import product


def rayleigh(cosine, length, first_band, second_band):
    """Complex exponential on a homogeneous interior segment, zero outside.

    The offset-j product appears length-j times in each direction.
    Passing length=None evaluates the limit for an infinitely long segment.
    """
    first_fraction = second_fraction = 1
    if length is not None:
        if length < 2:
            raise ValueError("Use an interior segment with at least two entries")
        first_fraction = Fraction(length - 1, length)
        second_fraction = Fraction(length - 2, length)
    double_cosine = 2 * cosine**2 - 1
    return 1 - 2 * first_band * cosine * first_fraction - 2 * second_band * double_cosine * second_fraction


def multiply(a, b):
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def positive_semidefinite(matrix):
    """Repeated exact Schur complements, including zero diagonal pivots."""
    while matrix:
        pivot = matrix[0][0]
        row = matrix[0][1:]
        if pivot < 0 or (pivot == 0 and any(row)):
            return False
        matrix = [line[1:] for line in matrix[1:]]
        if pivot:
            matrix = [[v - x * y / pivot for v, y in zip(line, row)]
                      for line, x in zip(matrix, row)]
    return True


def audit_chains(beta, minimum, maximum):
    """The exact spectral statement is equivalent to min*A <= A*M*A <= max*A."""
    checked = 0
    for size in range(1, 7):
        for edge_values in product((Fraction(3, 16), Fraction(1, 4), beta), repeat=size - 1):
            a = [[Fraction(i == j) for j in range(size)] for i in range(size)]
            lower = [row.copy() for row in a]  # I + L
            for i, b in enumerate(edge_values, 1):
                a[i][i - 1] = a[i - 1][i] = -b
                lower[i][i - 1] = b
            edges = (Fraction(0),) + edge_values
            scaled = [[v / (1 - b**2) for v in row] for row, b in zip(lower, edges)]
            m = multiply(list(zip(*lower)), scaled)
            ama = multiply(multiply(a, m), a)
            lower_residual = [[v - minimum * x for v, x in zip(r, s)] for r, s in zip(ama, a)]
            upper_residual = [[maximum * x - v for v, x in zip(r, s)] for r, s in zip(ama, a)]
            assert positive_semidefinite(lower_residual)
            assert positive_semidefinite(upper_residual)
            checked += 1
    return checked


def main():
    beta = Fraction(5, 16)
    t2 = beta**2 / (1 - beta**2)
    t1 = beta * t2
    maximizer = -t1 / (4 * t2)
    minimum = rayleigh(1, None, t1, t2)
    maximum = rayleigh(maximizer, None, t1, t2)
    condition = maximum / minimum
    assert maximizer == Fraction(-5, 64)
    assert minimum == Fraction(63, 88) and maximum == Fraction(96123, 78848)
    assert condition == Fraction(32041, 18816)
    print(f"min={minimum}, max={maximum}, limiting condition={condition}")
    checked = audit_chains(beta, minimum, maximum)
    print(f"Exact upper and lower Loewner inequalities held on all {checked} heterogeneous test chains.")
    u = Fraction(1, 2**23)
    eta = (2*u + u**2)*(1 + 2*beta)*(1 + beta)**2/(1-beta**2)
    rounded_bound = (maximum + eta)/(minimum - eta)
    assert rounded_bound == Fraction(17614736719872637, 10344194707029379)
    print(f"Rounded condition bound {rounded_bound} ~= {float(rounded_bound):.12f}")
    for length in (2, 50, 50_000):
        upper_witness = rayleigh(maximizer, length, t1, t2)
        lower_witness = rayleigh(1, length, t1, t2)
        assert minimum <= lower_witness <= upper_witness <= maximum
        print(f"interior length {length:>5}, condition lower bound {float(upper_witness / lower_witness):.9f}")


if __name__ == "__main__":
    main()
