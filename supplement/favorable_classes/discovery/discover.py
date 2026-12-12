"""Certify the exact optimal load-read budget of one screened-network output."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import json

D = 32

class ThermalGrid:
    """Periodic finite grid. A local API produces a symmetric thermal network."""
    def __init__(self, side):
        self.side = side
        self.cache = {}

    def wrap(self, value):
        return (value + self.side // 2) % self.side - self.side // 2

    def edge(self, i, j, axis):
        # One conductance per unoriented edge, indexed by its left/bottom site.
        return 1 + (((self.wrap(i) * 17) ^ (self.wrap(j) * 13) ^ (axis * 7)) % 6)

    def row(self, at):
        if at not in self.cache:
            i, j = at
            adjacent = [((self.wrap(i+1), j), self.edge(i,j,0)),
                        ((self.wrap(i-1), j), self.edge(i-1,j,0)),
                        ((i, self.wrap(j+1)), self.edge(i,j,1)),
                        ((i, self.wrap(j-1)), self.edge(i,j-1,1))]
            self.cache[at] = D-sum(c for _,c in adjacent), adjacent
        return self.cache[at]


def noise_discount(site, noisy):
    return Fraction(1,2) if noisy and (site[0]-site[1])%3==0 else Fraction(1)


def discover(side, bits, epsilon, noisy=False, max_depth=120, emit=None):
    grid = ThermalGrid(side)
    K = 1 << bits
    threshold = (1-epsilon)*K/(K-1)
    remaining, weights = Counter({(0,0):1}), Counter()
    visits = Counter()
    denominator = 1
    expansions = 0
    for h in range(1,max_depth+1):
        frontier = Counter()
        visits = Counter({site:D*w for site,w in visits.items()})
        visits.update(remaining)
        # Numerators of all masses use one common denominator D**h.
        weights = Counter({site:D*w for site,w in weights.items()})
        for site, mass in remaining.items():
            killing, neighbors = grid.row(site)
            weights[site] += mass*killing
            for target,c in neighbors:
                frontier[target] += mass*c
            expansions += 1
        remaining = frontier
        denominator *= D
        tail = sum(remaining.values())
        assert sum(weights.values()) + tail == denominator
        sorted_weights = sorted(((noise_discount(i,noisy)*w, i)
                                 for i,w in weights.items()),reverse=True)
        floor = 1-(1-Fraction(1,K))*(sum(v for v,_ in sorted_weights)+tail)/denominator
        if floor > epsilon:
            return dict(side=side,N=side**2,bits=bits,epsilon=str(epsilon),
                        limited_sensing=noisy,depth=h,distinct_operator_rows=len(grid.cache),
                        row_expansions=expansions,status="impossible even with all loads",
                        lower_error_all_reads=float(floor),lower_error_all_reads_fraction=str(floor))
        total = 0
        for q,(w,site) in enumerate(sorted_weights,1):
            before = total
            total += w
            if total >= denominator*threshold:
                if before+tail < denominator*threshold:
                    upper = 1-(1-Fraction(1,K))*Fraction(total,denominator)
                    lower_prev = 1-(1-Fraction(1,K))*min(1,Fraction(before+tail,denominator))
                    if emit:
                        emit.write_text(json.dumps(dict(side=side,bits=bits,epsilon=str(epsilon),
                              noisy=noisy,denominator=str(denominator//D),depth=h,
                              visits=[[i,j,str(v)] for (i,j),v in sorted(visits.items())],
                              load_sites=[list(x) for _,x in sorted_weights[:q]]),
                              separators=(",",":"))+"\n")
                    return dict(status="exact optimum",side=side,N=side**2,bits=bits,
                                epsilon=str(epsilon),limited_sensing=noisy,depth=h,
                                distinct_operator_rows=len(grid.cache),row_expansions=expansions,
                                optimal_load_reads=q,remaining_mass=str(Fraction(tail,denominator)),
                                attainable_error_fraction=str(upper),
                                lower_error_one_fewer_fraction=str(lower_prev),
                                attainable_error=float(upper),lower_error_one_fewer=float(lower_prev))
                break
    raise ValueError("no strict-gap certificate within depth cap")


def main():
    configs = [(8,Fraction(1,20),False),(8,Fraction(1,100),False),
               (8,Fraction(1,4),True),(8,Fraction(9,20),True)]
    rows = [discover(n,b,e,s,emit=(Path(__file__).parent/"witness.json")
                     if (n,b,e,s)==(1048576,8,Fraction(1,100),False) else None) for b,e,s in configs for n in (32,128,1024,1048576)]
    for result in rows:
        print(*(result.get(k) for k in ("side","epsilon","limited_sensing","depth",
              "distinct_operator_rows","optimal_load_reads","attainable_error","lower_error_one_fewer")))
    (Path(__file__).parent/"results.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
