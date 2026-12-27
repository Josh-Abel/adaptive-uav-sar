"""Phase 1 decisions. Record only public views during flight.

Use DecisionRecorder(name) as the Simulator strategy, passing strategy_name=name.
After each run call summarize_flight(map_id, recorder, result). Keep the compact
trace, release the result, then compare matched traces with first_divergence().
"""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import isclose
from struct import Struct

from ..search_strategies.adaptive_greedy import AdaptiveGreedyStrategy
from ..search_strategies.base_strategy import BaseStrategy, StrategyView
from ..search_strategies.fixed_rank import FixedRankedStrategy
from ..search_strategies.region_ranking import region_ranking_key
from ..simulation.results import SimulationResult, TerminationReason
from .controls import make_control

PAIRS = (('S3', 'C-B'), ('C-B', 'C-A'), ('C-C', 'C-A'),
         ('S3', 'C-C'), ('C-A', 'S2'))


class DecisionRecorder(BaseStrategy):
    """Delegate once per call. Keep one immutable public view per boundary."""

    def __init__(self, name: str):
        self.name = name
        if name == 'S2':
            self.policy = FixedRankedStrategy()
        elif name == 'S3':
            self.policy = AdaptiveGreedyStrategy()
        else:
            self.policy = make_control(name)
        self.decisions: list[tuple[StrategyView, int]] = []

    @property
    def updates_belief(self):
        return self.policy.updates_belief

    def reset(self, initial_view):
        self.decisions.clear()
        self.policy.reset(initial_view)

    def select_region(self, view):
        chosen = self.policy.select_region(view)
        record = (view, chosen)
        if view.completed_sweeps == len(self.decisions):
            self.decisions.append(record)
        elif not (self.decisions and self.decisions[-1] == record):
            raise ValueError('Inconsistent decision sequence.')
        return chosen


@dataclass(frozen=True)
class FlightTrace:
    name: str
    map_id: str
    target: tuple[int, int]
    seed: int
    inputs: tuple
    decisions: tuple
    # Before each choice: distance, movement count, observation count, physical digest.
    prefixes: tuple
    terminal: tuple


# Fixed-width records avoid storing a second copy of the physical history.
_MOVE = Struct('>4qdd?')
_OBS = Struct('>3qdd??')


def summarize_flight(map_id: str, recorder: DecisionRecorder,
                     result: SimulationResult) -> FlightTrace:
    """Evaluation only. Use completed visits to locate each observation prefix."""
    decisions = tuple(recorder.decisions)
    chosen = tuple(r for _, r in decisions)
    # The simulator rejects a zero-cost repeat before calling start_region.
    rejected = result.termination_reason == TerminationReason.NO_PROGRESS
    if not decisions or (chosen[:-1] if rejected else chosen) != result.regions_started:
        raise ValueError('Decisions do not match the flight.')
    if chosen[:-1] != result.regions_completed[:len(chosen) - 1]:
        raise ValueError('A new decision requires a completed sweep.')
    if result.strategy_name not in (recorder.name, type(recorder).__name__):
        raise ValueError('Wrong policy label.')
    inputs = (result.config, result.sensor, result.initial_belief.shape,
              *(sha256(a.tobytes()).digest() for a in
                (result.initial_belief, result.target_valid_mask, result.uav_traversable_mask)))
    moves, observations = result.movements, result.observations
    movement_hash, observation_hash = sha256(), sha256()
    mi = oi = 0

    def prefix(distance):
        nonlocal mi, oi
        while mi < len(moves) and moves[mi].total_distance <= distance:
            m = moves[mi]
            movement_hash.update(_MOVE.pack(*m.start, *m.end, m.distance,
                                            m.total_distance, m.phase == 'sweep'))
            mi += 1
        while oi < len(observations) and observations[oi].total_distance <= distance:
            o = observations[oi]
            observation_hash.update(_OBS.pack(o.index, *o.position, o.total_distance,
                                              o.detection_probability, o.detected,
                                              o.phase == 'sweep'))
            oi += 1
        return (distance, mi, oi, movement_hash.hexdigest(), observation_hash.hexdigest())

    # The launch observation occurs AFTER the first choice, even at distance zero.
    prefixes = [(0.0, 0, 0, movement_hash.hexdigest(), observation_hash.hexdigest())]
    for index in range(1, len(decisions)):
        visit = result.region_history[index - 1]
        if not visit.completed:
            raise ValueError('Incomplete visit before a decision.')
        prefixes.append(prefix(visit.end_distance))
    end = prefix(result.distance_traveled)
    if (mi, oi) != (len(moves), len(observations)):
        raise ValueError('Events after end of flight.')
    terminal = (end, result.termination_reason.value, result.final_position,
                result.regions_completed, result.interrupted_region)
    return FlightTrace(recorder.name, map_id, result.target_position,
                       result.config.random_seed, inputs, decisions, tuple(prefixes), terminal)


def _explain(trace, index, alternative):
    view, chosen = trace.decisions[index]
    # Reconstruct eligibility independently from confirmed choices.
    eligible = set(view.accessible_region_ids)
    if trace.name in ('C-A', 'C-B', 'S2'):
        start = index - index % len(eligible)
        eligible.difference_update(r for _, r in trace.decisions[start:index])
    scoring = trace.decisions[0][0] if trace.name == 'S2' else view
    key = region_ranking_key(scoring)
    keys = {r.id: key(r) for r in scoring.regions}
    if min(eligible, key=keys.get) != chosen:
        raise ValueError('Recorded choice is inconsistent with the ranking or cycle.')
    a, b = keys[chosen], keys[alternative]
    reason = 'eligibility'
    if alternative in eligible:
        fields = ('regional_mass', 'entry_distance', 'surrounding_mass', 'region_id')
        reason = next(field for field, x, y in zip(fields, a, b) if x != y)
    # Flag close calls for inspection only. Never round or change a choice.
    close = False
    if reason not in ('eligibility', 'region_id'):
        j = fields.index(reason)
        close = isclose(a[j], b[j], rel_tol=1e-12, abs_tol=1e-15)
    return dict(selected=chosen, eligible=sorted(eligible), ranking_position=scoring.position,
                deciding_field=reason, near_tie=close,
                scores=[dict(region_id=i, mass=-k[0], entry_distance=k[1],
                             surrounding_mass=-k[2]) for i, k in sorted(keys.items())])


def first_divergence(left: FlightTrace, right: FlightTrace) -> dict:
    """Return a JSON-ready paired record. Only compare observed decisions."""
    if (left.map_id, left.target, left.seed, left.inputs) != (
            right.map_id, right.target, right.seed, right.inputs):
        raise ValueError('Pair must share map, masks, target, sensor, seed and configuration.')
    info = dict(map_id=left.map_id, target=left.target, seed=left.seed,
                left=left.name, right=right.name)
    completed = Counter()
    for i, ((a, r), (b, s)) in enumerate(zip(left.decisions, right.decisions)):
        if (left.prefixes[i] != right.prefixes[i] or a.position != b.position
                or a.remaining_budget != b.remaining_budget
                or a.accessible_region_ids != b.accessible_region_ids):
            return dict(info, status='physical_mismatch', decision=i + 1)
        if r != s:
            distance, moves, obs, mh, oh = left.prefixes[i]
            return dict(info, status='different_choice', decision=i + 1,
                        position=a.position, distance_used=distance,
                        remaining_budget=a.remaining_budget,
                        completed_by_region=[completed[j] for j in range(len(a.regions))],
                        movement_count=moves, observation_count=obs,
                        movement_sha256=mh, observation_sha256=oh,
                        left_choice=_explain(left, i, s), right_choice=_explain(right, i, r))
        completed[r] += 1
    if len(left.decisions) != len(right.decisions) or left.terminal != right.terminal:
        return dict(info, status='physical_mismatch',
                    shared_choices=min(len(left.decisions), len(right.decisions)))
    return dict(info, status='identical_through_termination',
                shared_choices=len(left.decisions), termination=left.terminal[1])
