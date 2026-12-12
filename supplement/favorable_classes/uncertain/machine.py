"""Build and verify the autonomous interval-RC encoder with exact arithmetic."""
from collections import deque
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import json


class Encoder:
    def __init__(self, low, high, slack):
        assert 0 < low < high <= Q(1, 2) and slack > 0
        self.low, self.high, self.slack = low, high, slack
        self.spread = high - low
        self.j0 = 2
        while (1 - high) * (high / low) ** self.j0 < 1:
            self.j0 += 1
        smallest = min(self.gain_difference(j) for j in range(1, self.j0))
        self.window = self.j0 + 1
        while low ** self.window > smallest:
            self.window += 1
        self.cap = self.window
        while low ** (self.cap + 1) > 2 * slack:
            self.cap += 1
        self.mask = (1 << self.window) - 1
        self.initial = (0, self.cap)

    def gain_difference(self, j):
        l, h = self.low, self.high
        return (1-h)*h**j - (1-l)*l**j

    def advance(self, state, command):
        bits, register = state
        latest, previous = bits & 1, (bits >> 1) & 1
        length = register if latest == previous else 1
        new_register = length if command != latest else min(self.cap, length + 1)
        return (((bits << 1) | command) & self.mask, new_register)

    def represented_suffix(self, state):
        """A sufficiently long guaranteed input suffix in newest-first order."""
        bits, register = state
        window = tuple((bits >> j) & 1 for j in range(self.window))
        b = window[0]
        if b == window[1]:
            run = (b,) * register + ((1-b,) if register < self.cap else ())
        else:
            run = (b,) + (1-b,) * register + ((b,) if register < self.cap else ())
        small, large = sorted((window, run), key=len)
        assert large[:len(small)] == small
        return large

    def interval(self, state):
        l, h = self.low, self.high
        bits, m = state
        b = bits & 1
        if any(((bits >> j) & 1) == b for j in range(1, self.j0)):
            # Complement if needed, so that the transformed current bit is zero.
            ages = [j for j in range(1, self.window) if ((bits >> j) & 1) != b]
            lo = sum(((1-l)*l**j for j in ages), Q(0))
            hi = h**self.window + sum(((1-h)*h**j for j in ages), Q(0))
            length, rule = self.window, "near"
        elif m < self.cap:
            assert m + 1 >= self.j0
            lo, hi = l*(1-l**m), h*(1-h**m) + h**(m+2)
            length, rule = m + 2, "count"
        else:
            lo, hi = l*(1-l**m), h
            length, rule = m + 1, "saturated"
        return ((1-hi, 1-lo) if b else (lo, hi)), length, rule

    def verify(self, tree_depth):
        pending = deque([self.initial])
        seen = {self.initial}
        intervals, counts = {}, dict(near=0, count=0, saturated=0)
        assert all(v == 0 for v in self.represented_suffix(self.initial))
        while pending:
            state = pending.popleft()
            suffix = self.represented_suffix(state)
            (lo, hi), length, rule = self.interval(state)
            counts[rule] += 1
            assert length <= len(suffix) and 0 <= lo <= hi <= 1
            assert hi-lo <= self.spread + 2*self.slack
            if rule != "near":
                # Check the exact pattern used in the long-run endpoint formulas.
                b = suffix[0]
                known = (b,) + (1-b,) * state[1] + ((b,) if rule == "count" else ())
                assert known == suffix[:length]
            elif length != self.window:
                raise AssertionError("decoder used an incorrect short window")
            intervals[state] = lo, hi
            for u in (0, 1):
                nxt = self.advance(state, u)
                # Inductive language inclusion for every word, not a finite trace test.
                must = self.represented_suffix(nxt)
                extended = (u,) + suffix
                assert extended[:len(must)] == must
                if nxt not in seen:
                    seen.add(nxt)
                    pending.append(nxt)

        # Evaluate the recurrence independently for each retention.
        retentions = (self.low, (self.low+self.high)/2, self.high)
        traces = [(self.initial, (Q(0),)*3)]
        simulated = 0
        for _ in range(tree_depth):
            following = []
            for (s, outputs), u in product(traces, (0, 1)):
                nxt = self.advance(s, u)
                values = tuple(a*x+(1-a)*u for a,x in zip(retentions, outputs))
                lo, hi = intervals[nxt]
                assert all(lo <= x <= hi for x in values)
                simulated += len(values)
                following.append((nxt, values))
            traces = following

        early_runs, remaining = 0, self.low
        while remaining > 2*self.slack:
            early_runs += 1
            remaining *= self.low
        lower = early_runs + 1
        fixed_window = max(1, early_runs + 1) if self.spread + 2*self.slack < 1 else 0
        if fixed_window:
            assert self.low**fixed_window <= 2*self.slack
            assert fixed_window == 1 or self.low**(fixed_window-1) > 2*self.slack
        return dict(best_fixed_window_bits=fixed_window, short_window=self.window, oldest_threshold=self.j0,
                    run_cap=self.cap, lower_labels=lower, reachable_labels=len(seen),
                    lower_bits=(lower-1).bit_length(), upper_bits=(len(seen)-1).bit_length(),
                    verified_transitions=2*len(seen), checked_device_outputs=simulated,
                    decoder_branches=counts)


def main():
    l,h = Q(1,4),Q(1,3)
    rows = []
    for p in (10, 20, 40, 80, 256, 1024):
        machine = Encoder(l,h,Q(1,2**p))
        rows.append(dict(slack_power=p, **machine.verify(tree_depth=9)))
    # Exercise parameter intervals for which the fixed short window changes.
    other = []
    for a,b in [(Q(1,3),Q(1,2)), (Q(1,8),Q(1,2)), (Q(2,5),Q(9,20)), (Q(1,3),Q(3,8))]:
        machine = Encoder(a,b,Q(1,2**20))
        other.append(dict(low=str(a), high=str(b), **machine.verify(tree_depth=7)))
    report = dict(low=str(l),high=str(h),floor=str((h-l)/2),examples=rows,
                  other_parameter_intervals=other)
    Path(__file__).with_name("machine_results.json").write_text(json.dumps(report,indent=2)+"\n")
    for row in rows:
        print("p={slack_power:4d}  M={run_cap:3d}  labels {lower_labels}..{reachable_labels}  bits {lower_bits}..{upper_bits}".format(**row))


if __name__ == "__main__":
    main()
