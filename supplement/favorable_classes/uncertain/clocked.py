"""Exact free-clock RC predictor. Run directly to rebuild clocked_results.json."""
import json
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path


class ClockedPredictor:
    """Predict after commands numbered 1,2,... with a public exact clock."""

    def __init__(self, low, high, slack, A):
        self.low, self.high, self.slack, self.A = low, high, slack, A
        self.floor = (high - low) / 2
        self.midpoint = (high + low) / 2
        # q <= (1 + 1/A)p; all these comparisons are rational.
        power_ratio = low**A / high**(A + 1)
        assert power_ratio < 1
        self.P = 1
        while power_ratio**self.P > (1 - high)**A:
            self.P += 1
        nearby = ((A + 1) * self.P + A - 1) // A
        d_min = min((1 - high) * high**j - (1 - low) * low**j
                    for j in range(1, nearby + 1))
        self.k = nearby + 1
        while low**self.k > d_min:
            self.k += 1
        self.M = 1
        residual = low
        while residual > slack:
            self.M += 1
            residual *= low
        self.window_mask = 2**self.k - 1

    @staticmethod
    def cell(t, code):
        level, offset = code
        width = 1 << level
        index = (t - 1) // width - offset
        return index * width, width

    def encode_cell(self, t, start, width):
        while True:
            parent_width = 2 * width
            parent_start = (start // parent_width) * parent_width
            parent_end = parent_start + parent_width - 1
            if t - parent_end < self.A * parent_width:
                break
            width, start = parent_width, parent_start
        p = t - (start + width - 1)
        if p >= self.M:
            return None
        offset = (t - 1) // width - start // width
        assert 0 <= offset <= 2 * self.A + 2
        return width.bit_length() - 1, offset

    def step(self, state, t, bit):
        window, older = state
        # The older timestamp encoded at the new time is strictly before t.
        if t == 1:
            older = None  # The virtual previous symbol is zero at t=0.
        elif (window & 1) != ((window >> 1) & 1):
            older = self.encode_cell(t, t - 2, 1)
        elif older is not None:
            older = self.encode_cell(t, *self.cell(t - 1, older))
        return ((window << 1) | bit) & self.window_mask, older

    @lru_cache(maxsize=None)
    def local_prediction(self, normalized_window):
        low, high = self.low, self.high
        lower, upper = F(0), high**self.k
        for j in range(1, self.k):
            if (normalized_window >> j) & 1:
                lower += (1 - low) * low**j
                upper += (1 - high) * high**j
        assert upper - lower <= 2 * self.floor
        return (lower + upper) / 2

    def prediction(self, state, t):
        window, older = state
        latest = window & 1
        normalized = window ^ (self.window_mask if latest else 0)
        if (normalized >> 1) & 1 == 0:
            value = self.local_prediction(normalized)
        elif older is None:
            value = self.midpoint
        else:
            start, width = self.cell(t, older)
            p, q = t - start - width + 1, t - start
            if p < self.P:
                value = self.local_prediction(normalized)
            else:
                assert self.low**p <= (1 - self.high) * self.high**q
                value = self.midpoint - self.low**p
        return 1 - value if latest else value


def check_trajectories(predictor, depth):
    """Every binary word across finite tree, exact rational trajectories."""
    a_values = [predictor.low, (predictor.low + predictor.high) / 2, predictor.high]
    level = [((0, None), (F(0),) * 3)]
    count = 0
    maximum_error = 0
    for time in range(1, depth + 1):
        nxt = []
        for state, outputs in level:
            for bit in (0, 1):
                updated = predictor.step(state, time, bit)
                prediction = predictor.prediction(updated, time)
                actual = tuple(a * x + (1-a) * bit for a, x in zip(a_values, outputs))
                error = max(abs(x - prediction) for x in actual)
                assert error <= predictor.floor + predictor.slack
                maximum_error = max(error, maximum_error)
                nxt.append((updated, actual))
                count += 1
        level = nxt
    return {'depth': depth, 'nonempty_words': count, 'trajectories': count * 3,
            'actual_maximum_error': str(maximum_error)}


def check_clock_updates(predictor):
    """Track one event at many clock phases, reusing only the relative code."""
    phases = [0, 7, 31, 50, 193, 505, (1 << 100) + 19, (1 << 160) + 131]
    maximum_offset = 0
    max_level = 0
    count = 0
    saturations = 0
    for timestamp in phases:
        code = predictor.encode_cell(timestamp + 1, timestamp, 1)
        for age in range(1, 2 * predictor.M + 10):
            time = timestamp + age
            if age > 1 and code is not None:
                code = predictor.encode_cell(time, *predictor.cell(time - 1, code))
            if code is None:
                assert age >= predictor.M
                saturations += 1
            else:
                assert code == predictor.encode_cell(time, timestamp, 1)
                start, width = predictor.cell(time, code)
                assert start <= timestamp < start + width
                p, q = time - start - width + 1, time - start
                assert p <= age <= q
                assert predictor.A * q <= (predictor.A + 1) * p
                maximum_offset = max(maximum_offset, code[1])
                max_level = max(max_level, code[0])
            count += 1
    return dict(tracked_updates=count, start_phases=list(map(str,phases)),
                maximum_recorded_level=max_level, maximum_offset=maximum_offset,
                saturated_updates=saturations)


def check_cells(predictor):
    times = [1, 5, 17, 125, 401, 2003, (1 << 100) + 19, (1 << 160) + 131]
    max_states = 0
    max_per_scale = 0
    count = 0
    for time in times:
        by_level = Counter()
        cells = set()
        for age in range(1, min(time, 2*predictor.M + 10) + 1):
            code = predictor.encode_cell(time, time - age, 1)
            if code is not None:
                cells.add(code)
            count += 1
        for level, _ in cells:
            by_level[level] += 1
        assert max(by_level.values()) <= 2 * predictor.A + 3
        max_per_scale = max(max_per_scale, max(by_level.values()))
        max_states = max(max_states, len(cells))
    return dict(timestamp_age_pairs=count, max_active_cells_at_one_time=max_states,
                max_cells_at_one_scale=max_per_scale)


def check_long_predictions(predictor):
    """Complete updates and readouts after long runs at two clock phases."""
    commands = []
    for run, bit in [(81, 1), (2, 0), (159, 1), (1, 0), (611, 1),
                     (4, 0), (1, 1), (144, 0), (2, 1), (525, 0), (1, 1)]:
        commands.extend([bit] * run)
    phases = [0, (1 << 100) + 19]
    a_vals = [predictor.low, (predictor.low + predictor.high)/2, predictor.high]
    for base in phases:
        state, values = (0, None), [F(0)]*3
        for step, bit in enumerate(commands, 1):
            state = predictor.step(state, base + step, bit)
            prediction = predictor.prediction(state, base + step)
            values = [a*x+(1-a)*bit for a, x in zip(a_vals, values)]
            assert max(abs(x-prediction) for x in values) <= predictor.floor + predictor.slack
    return {'commands_per_phase': len(commands), 'phases': list(map(str,phases)),
            'trajectory_comparisons': len(commands)*len(phases)*len(a_vals)}


def check_separation(predictor):
    """Build an exact same-time packing from the two device endpoints."""
    p, exponents = 1, []
    while predictor.low**p >= 4*predictor.slack:
        exponents.append(p)
        new_p = p + 1
        while 4*predictor.high**new_p > predictor.low**p:
            new_p += 1
        p = new_p
    exponents.append(p)
    for p, q in zip(exponents, exponents[1:]):
        assert predictor.low**p - predictor.high**q > 2*predictor.slack
    return {'slack': '4^-512', 'distinct_labels_required': len(exponents),
            'common_final_time': exponents[-1], 'exponents': exponents}


if __name__ == '__main__':
    small = ClockedPredictor(F(1,4), F(1,3), F(1,4)**6, 8)
    large = ClockedPredictor(F(1,4), F(1,3), F(1,4)**512, 8)
    results = {'physical_parameters': ['1/4','1/3'], 'A': large.A,
               'P': large.P, 'fixed_window': large.k,
               'short_tree': check_trajectories(small, 14),
               'long_clock_phases': check_clock_updates(large),
               'clocked_cell_count': check_cells(large),
               'long_readouts': check_long_predictions(large),
               'fixed_time_separation': check_separation(large)}
    target = Path(__file__).with_name('clocked_results.json')
    target.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))
