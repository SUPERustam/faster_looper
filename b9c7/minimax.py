from functools import lru_cache
import json
from lookahead import load, out, plan, root, successors

START = (0, -1, -1, -1)
PRICES = (1, 2, 4, 8, 16, 32)
READ_COST = 4


@lru_cache(None)
def options(start):
    # For each possible endpoint retain the largest number of idle ticks
    # unnecessarily routed dense among paths to that exact endpoint.
    front = {start: 0}
    route = ''
    result = []
    for _ in range(8):
        dense = any(state[3] >= 0 for state in front)
        route += 'D' if dense else 'I'
        following = {}
        for state, misses in front.items():
            total = misses + int(dense and state[3] < 0)
            endpoints = (None,) if state[3] == 30 else successors(state)
            for endpoint in endpoints:
                following[endpoint] = max(total, following.get(endpoint, -1))
        result.append((route, following))
        if None in following:
            break
        front = following
    return result


@lru_cache(None)
def solve(state, price):
    choices = []
    for route, ends in options(state):
        worst = max(misses * price + (solve(end, price)[0] if end else 0)
                    for end, misses in ends.items())
        choices.append((READ_COST + worst, -len(route), route))
    value, _, route = min(choices)
    return value, route


def replay(states, choose):
    pos = reads = lost = 0
    used = set()
    while pos < len(states):
        route = choose(states[pos])
        window = states[pos:pos + len(route)]
        assert len(window) == len(route)
        for letter, state in zip(route, window):
            assert letter == 'D' or state[3] < 0
            lost += int(letter == 'D' and state[3] < 0)
        reads += 1
        used.add(route)
        pos += len(route)
    return dict(reads=reads, lost=lost, patterns=sorted(used))


def run():
    # Build every policy before opening any measured schedule.
    bounds = {price: solve(START, price)[0] for price in PRICES}
    train_paths = sorted(root.glob('train*.pt'))
    valid_paths = sorted(root.glob('validation*.pt'))
    assert (len(train_paths), len(valid_paths)) == (4, 12)
    totals = {price: [0, 0] for price in PRICES}
    baseline = [0, 0]
    with (out / 'results.jsonl').open('x') as dest:
        def emit(row):
            print(json.dumps(row), file=dest, flush=True)
            print(json.dumps(row), flush=True)

        def evaluate(path):
            states = load(path)
            fixed = replay(states, lambda s: plan(s, 8, 1))
            candidates = {}
            for price in PRICES:
                result = replay(states, lambda s: solve(s, price)[1])
                assert READ_COST * result['reads'] + price * result['lost'] <= bounds[price]
                candidates[price] = result
            return dict(trace=path.stem, ticks=len(states), one_commit=dict(reads=31,lost=0),
                        fixed=fixed, candidates=candidates)

        for path in train_paths:
            row = evaluate(path)
            for i, key in enumerate(('reads', 'lost')):
                baseline[i] += row['fixed'][key]
                for price in PRICES:
                    totals[price][i] += row['candidates'][price][key]
            emit(row)
        # Prefer policies preserving at least the fixed policy's retained idle count.
        selected = min(PRICES, key=lambda p: (max(0, totals[p][1]-baseline[1]),
                                              totals[p][0], totals[p][1], p))
        emit(dict(selected=selected, worst_case_bounds=bounds, train_totals=totals,
                  train_fixed=baseline))
        for path in valid_paths:
            row = evaluate(path)
            row['primary'] = row['candidates'][selected]
            emit(row)


if __name__ == '__main__':
    run()
