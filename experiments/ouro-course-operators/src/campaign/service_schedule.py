"""Deterministic four-arm order schedules and CPU-checkable service accounting."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import itertools
import json
import math
import random

METHODS = ("native", "reusable", "projected", "witness")
ORDERS_PER_CYCLE = math.factorial(len(METHODS))


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def prompt_sha256(ids: list[int]) -> str:
    """Hash the actual input token sequence, including the final seed token."""
    return canonical_sha256([int(token) for token in ids])


def build_schedule(seed: int, prompt_count: int = 32, cycles: int = 4,
                   methods: tuple[str, ...] = METHODS) -> list[dict]:
    """Shuffle all 24 method orders per cycle and assign 3 distinct orders/prompt."""
    methods = tuple(methods)
    if len(methods) != 4 or len(set(methods)) != 4:
        raise ValueError("the service schedule requires four unique methods")
    if (prompt_count, cycles) != (32, 4):
        raise ValueError("the J schedule is fixed at 32 prompts and four cycles")
    permutations = list(itertools.permutations(methods))
    if len(permutations) != ORDERS_PER_CYCLE:
        raise ValueError("unexpected permutation count")

    rng = random.Random(seed)
    used: dict[int, set[tuple[str, ...]]] = {p: set() for p in range(prompt_count)}
    rows = []
    for cycle in range(cycles):
        cycle_orders = permutations.copy()
        rng.shuffle(cycle_orders)  # exactly one shuffle of the complete set per cycle
        active_prompts = [p for p in range(prompt_count) if p % cycles != cycle]
        if len(active_prompts) != ORDERS_PER_CYCLE:
            raise ValueError("each cycle must contain exactly 24 prompt assignments")

        choices = {
            p: [(position, order) for position, order in enumerate(cycle_orders)
                if order not in used[p]]
            for p in active_prompts
        }
        owners: dict[tuple[str, ...], int] = {}

        def augment(prompt: int, seen: set[tuple[str, ...]]) -> bool:
            for _position, order in choices[prompt]:
                if order in seen:
                    continue
                seen.add(order)
                previous = owners.get(order)
                if previous is None or augment(previous, seen):
                    owners[order] = prompt
                    return True
            return False

        for prompt in sorted(active_prompts, key=lambda p: (len(choices[p]), p)):
            if not augment(prompt, set()):
                raise ValueError("could not match distinct orders to prompts")

        for position, order in enumerate(cycle_orders):
            prompt = owners[order]
            order_list = list(order)
            rows.append({
                "request_index": len(rows),
                "prompt_index": prompt,
                "cycle": cycle,
                "permutation_position": position,
                "order": order_list,
                "order_sha256": canonical_sha256(order_list),
            })
            used[prompt].add(order)

    validate_schedule(rows, prompt_count=prompt_count, cycles=cycles, methods=methods)
    return rows


def validate_schedule(schedule: list[dict], prompt_count: int = 32, cycles: int = 4,
                      methods: tuple[str, ...] = METHODS) -> dict:
    methods = tuple(methods)
    expected_orders = set(itertools.permutations(methods))
    if len(schedule) != prompt_count * 3 or len(schedule) != cycles * ORDERS_PER_CYCLE:
        raise ValueError("schedule must contain 96 requests: 32 prompts by 3 observations")
    if [row.get("request_index") for row in schedule] != list(range(len(schedule))):
        raise ValueError("request indices must be consecutive and ordered")

    by_cycle: dict[int, list[dict]] = defaultdict(list)
    by_prompt: dict[int, list[dict]] = defaultdict(list)
    positions = Counter()
    for row in schedule:
        order = tuple(row.get("order", ()))
        if order not in expected_orders:
            raise ValueError("schedule contains an invalid method order")
        if row.get("order_sha256") != canonical_sha256(list(order)):
            raise ValueError("order hash does not match the recorded order")
        by_cycle[row["cycle"]].append(row)
        by_prompt[row["prompt_index"]].append(row)
        for position, mode in enumerate(order):
            positions[(mode, position)] += 1

    for cycle in range(cycles):
        group = by_cycle[cycle]
        if len(group) != ORDERS_PER_CYCLE:
            raise ValueError(f"cycle {cycle} does not have 24 requests")
        if {row["permutation_position"] for row in group} != set(range(ORDERS_PER_CYCLE)):
            raise ValueError(f"cycle {cycle} positions are incomplete")
        if {tuple(row["order"]) for row in group} != expected_orders:
            raise ValueError(f"cycle {cycle} does not contain every permutation once")
        if len({row["prompt_index"] for row in group}) != ORDERS_PER_CYCLE:
            raise ValueError(f"cycle {cycle} repeats a prompt")

    for prompt in range(prompt_count):
        group = by_prompt[prompt]
        if len(group) != 3:
            raise ValueError(f"prompt {prompt} does not have exactly three observations")
        if len({tuple(row["order"]) for row in group}) != 3:
            raise ValueError(f"prompt {prompt} repeats a method order")
        if len({row["cycle"] for row in group}) != 3:
            raise ValueError(f"prompt {prompt} repeats a cycle")

    if any(positions[(mode, position)] != 24
           for mode in methods for position in range(len(methods))):
        raise ValueError("each arm must appear 24 times in every method position")
    return {
        "requests": len(schedule),
        "prompts": prompt_count,
        "observations_per_prompt": 3,
        "cycles": cycles,
        "permutations_per_cycle": ORDERS_PER_CYCLE,
        "arm_position_observations": 24,
    }


def validate_service_records(schedule: list[dict], records: list[dict], steps: int = 32,
                             prefix_len: int = 512, seed_len: int = 1,
                             batch: int = 1, methods: tuple[str, ...] = METHODS) -> dict:
    methods = tuple(methods)
    schedule_hash = canonical_sha256(schedule)
    request_map = {row["request_index"]: row for row in schedule}
    expected_count = len(schedule) * len(methods)
    if len(records) != expected_count:
        raise ValueError(f"expected {expected_count} per-arm request records, got {len(records)}")

    by_request: dict[int, dict[str, dict]] = defaultdict(dict)
    prompt_hashes = {}
    positions = Counter()
    for row in records:
        req = row.get("request_index")
        if req not in request_map:
            raise ValueError("request record is not in the service schedule")
        scheduled = request_map[req]
        mode = row.get("mode")
        method_position = row.get("method_position")
        required = ("cycle", "permutation_position", "prompt_index", "order_sha256",
                    "schedule_sha256", "prompt_sha256", "prefix_len", "seed_len", "ids",
                    "fallbacks", "request_ms", "raw_peak_mib", "common_model_resident_mib",
                    "private_resident_mib", "other_private_resident_mib", "peak_mib")
        if any(key not in row for key in required):
            raise ValueError("request record is missing required trace or accounting fields")
        if mode not in methods or not isinstance(method_position, int):
            raise ValueError("request record has invalid arm or method position")
        if row["cycle"] != scheduled["cycle"] or row["permutation_position"] != scheduled["permutation_position"]:
            raise ValueError("request record cycle/position differs from its schedule")
        if row["prompt_index"] != scheduled["prompt_index"]:
            raise ValueError("request record prompt differs from its schedule")
        if row.get("method_order") != scheduled["order"]:
            raise ValueError("request record does not preserve the full method order")
        if row["order_sha256"] != scheduled["order_sha256"] or row["schedule_sha256"] != schedule_hash:
            raise ValueError("request record schedule hash does not match")
        if method_position >= len(methods) or scheduled["order"][method_position] != mode:
            raise ValueError("arm does not match its recorded method position")
        if mode in by_request[req]:
            raise ValueError("duplicate arm record for a request")
        if row["prefix_len"] != prefix_len or row["seed_len"] != seed_len:
            raise ValueError("logged prefix/seed lengths differ from J context convention")

        token_rows = row["ids"]
        if (isinstance(token_rows, list) and len(token_rows) == batch
                and all(isinstance(tokens, list) for tokens in token_rows)):
            outputs = token_rows
        elif batch == 1 and isinstance(token_rows, list) and all(isinstance(x, int) for x in token_rows):
            outputs = [token_rows]
        else:
            raise ValueError("generated IDs must be a batch-shaped token list")
        if len(outputs) != batch or any(len(tokens) != steps for tokens in outputs):
            raise ValueError("every request must record the complete generated token sequence")
        if any(not isinstance(token, int) for tokens in outputs for token in tokens):
            raise ValueError("generated IDs must be integer token IDs")

        fallback = row["fallbacks"]
        if not isinstance(fallback, int) or fallback < 0:
            raise ValueError("fallback accounting must be a nonnegative integer")
        request_ms = float(row["request_ms"])
        if not math.isfinite(request_ms) or request_ms <= 0:
            raise ValueError("request latency must be finite and positive")
        raw_peak = float(row["raw_peak_mib"])
        common_resident = float(row["common_model_resident_mib"])
        private_resident = float(row["private_resident_mib"])
        adjustment = float(row["other_private_resident_mib"])
        attributed_peak = float(row["peak_mib"])
        if not all(math.isfinite(x) for x in
                   (raw_peak, common_resident, private_resident, adjustment, attributed_peak)):
            raise ValueError("peak accounting must be finite")
        if min(raw_peak, common_resident, private_resident, adjustment, attributed_peak) < 0:
            raise ValueError("raw peaks and common/private resident allocations must be nonnegative")
        if abs((raw_peak - adjustment) - attributed_peak) > 1e-6:
            raise ValueError("attributed peak does not equal raw process peak less other private residency")

        prompt_hash = row["prompt_sha256"]
        if not isinstance(prompt_hash, str) or len(prompt_hash) != 64:
            raise ValueError("prompt hash must be a SHA-256 digest")
        previous_hash = prompt_hashes.setdefault(row["prompt_index"], prompt_hash)
        if previous_hash != prompt_hash:
            raise ValueError("same J prompt index has inconsistent input token hashes")
        by_request[req][mode] = row
        positions[(mode, method_position)] += 1

    if any(set(by_request[req]) != set(methods) for req in request_map):
        raise ValueError("each scheduled block must contain one record for all four arms")
    private_by_mode = {}
    common_resident_values = []
    for row in records:
        mode = row["mode"]
        private = float(row["private_resident_mib"])
        if mode in private_by_mode and abs(private_by_mode[mode] - private) > 1e-6:
            raise ValueError("per-arm private resident allocation changed across service requests")
        private_by_mode[mode] = private
        common_resident_values.append(float(row["common_model_resident_mib"]))
    if len(private_by_mode) != len(methods):
        raise ValueError("private resident accounting is missing an arm")
    expected_prompts = len({row["prompt_index"] for row in schedule})
    if len(set(prompt_hashes.values())) != expected_prompts:
        raise ValueError("the 32 prompt indices must hash to 32 distinct input sequences")
    if max(common_resident_values) - min(common_resident_values) > 1e-6:
        raise ValueError("common model residency changed during the service schedule")
    for row in records:
        expected_other = sum(value for mode, value in private_by_mode.items() if mode != row["mode"])
        if abs(float(row["other_private_resident_mib"]) - expected_other) > 1e-6:
            raise ValueError("other-arm adjustment is not the sum of private resident allocations")
    if any(positions[(mode, position)] != 24
           for mode in methods for position in range(len(methods))):
        raise ValueError("request log must contain 24 observations per arm per position")
    return {
        "request_blocks": len(schedule),
        "arm_request_records": len(records),
        "tokens_per_arm_request": steps,
        "valid_request_times": len(records),
        "arm_position_observations": 24,
        "prompts_hashed": len(prompt_hashes),
        "common_model_resident_mib": common_resident_values[0],
        "private_resident_by_mode_mib": private_by_mode,
        "schedule_sha256": schedule_hash,
    }


def clustered_bootstrap(records: list[dict], methods: tuple[str, ...] = METHODS,
                        replicates: int = 20_000, seed: int = 217) -> dict:
    """Bootstrap paired arm summaries by resampling 32 prompt clusters, not 96 rows."""
    import numpy as np

    methods = tuple(methods)
    if replicates < 1:
        raise ValueError("bootstrap needs at least one replicate")
    request_data: dict[int, dict] = {}
    for row in records:
        request = request_data.setdefault(row["request_index"], {
            "prompt_index": row["prompt_index"], "times": {}})
        if request["prompt_index"] != row["prompt_index"] or row["mode"] in request["times"]:
            raise ValueError("paired bootstrap received conflicting request records")
        request["times"][row["mode"]] = float(row["request_ms"])

    clusters: dict[int, list[dict]] = defaultdict(list)
    for request in request_data.values():
        if set(request["times"]) != set(methods):
            raise ValueError("paired bootstrap requires all four arms per request")
        clusters[request["prompt_index"]].append(request["times"])
    prompt_ids = sorted(clusters)
    if len(prompt_ids) != 32 or any(len(clusters[p]) != 3 for p in prompt_ids):
        raise ValueError("paired bootstrap requires 32 prompts with three observations each")

    times = np.asarray([
        [[float(row[mode]) for mode in methods] for row in sorted(
            clusters[p], key=lambda x: tuple(x[m] for m in methods))]
        for p in prompt_ids
    ], dtype=float)
    if times.shape != (32, 3, len(methods)) or not np.isfinite(times).all():
        raise ValueError("paired request times are incomplete or non-finite")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(prompt_ids), size=(replicates, len(prompt_ids)))
    sampled = times[draws]

    def triple(point: float, values) -> list[float]:
        bounds = np.quantile(values, [0.025, 0.975])
        return [float(point), float(bounds[0]), float(bounds[1])]

    arms = {}
    for i, mode in enumerate(methods):
        boot = np.median(sampled[:, :, :, i].reshape(replicates, -1), axis=1)
        arms[mode] = triple(float(np.median(times[:, :, i])), boot)

    pairs = {}
    for i, candidate in enumerate(methods):
        pairs[candidate] = {}
        for j, reference in enumerate(methods):
            if i == j:
                continue
            candidate_values = sampled[:, :, :, i].reshape(replicates, -1)
            reference_values = sampled[:, :, :, j].reshape(replicates, -1)
            difference_boot = np.median(candidate_values - reference_values, axis=1)
            saving_boot = np.median(100 * (1 - candidate_values / reference_values), axis=1)
            difference = np.median(times[:, :, i] - times[:, :, j])
            saving = np.median(100 * (1 - times[:, :, i] / times[:, :, j]))
            pairs[candidate][reference] = {
                "difference_ms": triple(float(difference), difference_boot),
                "saving_pct": triple(float(saving), saving_boot),
                "paired_observations": len(prompt_ids) * 3,
            }
    return {
        "bootstrap_unit": "prompt",
        "prompts": len(prompt_ids),
        "observations_per_prompt": 3,
        "paired_observations": len(prompt_ids) * 3,
        "replicates": replicates,
        "request_ms": arms,
        "pairs": pairs,
    }
