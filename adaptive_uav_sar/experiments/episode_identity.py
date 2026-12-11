"""Verify restricted Phase 6 equivalences and plan physical episodes.

All analysis requests survive. Only explicit protocol rules may join named
conditions, and every proposed join compares exact effective initialized inputs.
A small set of real runner comparisons must pass before a plan is returned.
"""
from collections import Counter
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from hashlib import sha256
from pathlib import Path
import platform
import sys
from typing import TYPE_CHECKING, Iterable, Mapping

import numpy as np

from .experiment_config import EPSILON_VALUES, ExperimentConfig, StrategyConfig
from .experiment_matrix import (
    ExperimentMatrix, ExperimentRequest, array_fingerprint, build_experiment_matrix,
    content_id,
)
from .target_selection import Cell

if TYPE_CHECKING:
    from ..scenario_preparation import PreparedScenario
    from ..simulation.config import SimulationConfig
    from ..simulation.detection_model import DetectionModel
    from ..simulation.results import SimulationResult
    from .preparation_diagnostics import PreparationReport

ConditionKey = tuple[str, Cell, str, str, int]
RULES = ('R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8')
IDENTITY_VERSION = 'phase6-effective-v1'


class EquivalenceError(RuntimeError):
    """Unsafe or unverified reuse; no episode plan should be published."""


@dataclass(frozen=True)
class EffectiveInputs:
    """Exact initialized inputs and behavior-affecting execution controls.

    Floor epsilon is absent from controls only because its complete initialized
    effect is included in the belief/weight fingerprints. Raw labels are absent.
    The initialized masks and reachability are retained conservatively.
    """
    compatibility_id: str
    policy: str
    position: Cell
    controls_id: str
    sensor_id: str
    initial_belief: str
    initial_weights: str
    target_valid_mask: str
    uav_traversable_mask: str
    reachable_mask: str

    @property
    def fingerprint(self) -> str:
        """Stable exact-input fingerprint, before approved-rule restrictions."""
        return content_id('inputs', asdict(self))


@dataclass(frozen=True)
class RuleWitness:
    """A deterministic representative comparison using the real runner."""
    rule: str
    candidate: ConditionKey
    source: ConditionKey
    runs: int


@dataclass(frozen=True)
class RuleSummary:
    """One rule's actual savings, verification witnesses and non-applicability."""
    rule: str
    eliminated: int
    witnesses: tuple[RuleWitness, ...]
    skipped_exact_mismatch: int = 0

    @property
    def status(self) -> str:
        """A rule with no merge has not been needed in this experiment."""
        return 'verified' if self.witnesses else 'not_applicable'


@dataclass(frozen=True)
class PhysicalEpisode:
    """One planned execution and the direct, canonical source request."""
    episode_id: str
    source_request_id: str
    condition_key: ConditionKey
    effective_inputs: EffectiveInputs
    request_count: int


@dataclass(frozen=True)
class EpisodeAssignment:
    """Direct request-to-episode link; reuse_rules is explanatory, not a chain."""
    request_id: str
    source_episode_id: str
    reuse_rules: tuple[str, ...]


@dataclass(frozen=True)
class EpisodePlan:
    """Verified plan, not completed episode results or an execution log."""
    experiment_id: str
    compatibility_id: str
    episodes: tuple[PhysicalEpisode, ...]
    assignments: tuple[EpisodeAssignment, ...]
    rules: tuple[RuleSummary, ...]
    unique_named_conditions: int

    @property
    def verification_runs(self) -> int:
        """Number of small verification executions (not pilot data)."""
        return sum(w.runs for r in self.rules for w in r.witnesses)


def simulator_compatibility_id() -> str:
    """Fingerprint execution source files and the numerical runtime.

    Conservative by design: source changes (even comments), Python/NumPy or
    platform changes invalidate episode IDs. Exclude docs and output scripts.
    """
    root = Path(__file__).resolve().parents[1]
    names = ['run_simulation.py', 'scenario_preparation.py',
             'experiments/experiment_config.py', 'experiments/corruption_configs.py',
             'experiments/episode_identity.py']
    for folder in ('simulation', 'search_strategies', 'belief_map_updating'):
        paths = sorted((root / folder).rglob('*.py'))
        if not paths:
            raise EquivalenceError(f'Missing execution source directory: {folder}.')
        names.extend(p.relative_to(root).as_posix() for p in paths)
    source = {name: sha256((root / name).read_bytes()).hexdigest() for name in names}
    return content_id('compat', dict(version=IDENTITY_VERSION, source=source,
        python=sys.version, implementation=platform.python_implementation(),
        numpy=np.__version__, system=platform.system(), machine=platform.machine(),
        byteorder=sys.byteorder))


@dataclass(frozen=True)
class _Initialized:
    """Cached initialization, independent of explicit target and sensor seed."""
    policy: str
    initial_belief: str
    initial_weights: str
    target_valid_mask: str
    uav_traversable_mask: str
    reachable_mask: str
    controls: tuple[tuple[str, object], ...]


def state_array_fingerprint(array: np.ndarray) -> str:
    """Include actual strides; reduction order may depend on array layout."""
    a = np.asarray(array)
    return content_id('array', dict(bytes=array_fingerprint(a), strides=a.strides))


def _initialize(scenario: 'PreparedScenario', config: 'SimulationConfig',
                position: Cell, strategy: StrategyConfig) -> _Initialized:
    """Use the production input resolver and real SimulationState initialization."""
    from ..run_simulation import resolve_episode_inputs
    from ..simulation.state import SimulationState

    scenario.validate_config(config)
    prior, episode_config, policy = resolve_episode_inputs(
        scenario, config, strategy.strategy, strategy.epsilon)
    # Construct the actual state: floor exactly once, with production mask handling
    # and lazy normalization. No movement, sensor draws or policy decisions occur.
    state = SimulationState(episode_config, prior, position,
                            scenario.target_valid_mask, scenario.uav_traversable_mask)
    controls = asdict(episode_config)
    # The floor affects initialization; seed affects the later sensor RNG.
    del controls['probability_floor']
    del controls['random_seed']
    policy_type = type(policy)
    return _Initialized(f'{policy_type.__module__}.{policy_type.__qualname__}',
        state_array_fingerprint(state.initial_belief), state_array_fingerprint(state.belief_map.weights),
        state_array_fingerprint(state.target_valid_mask), state_array_fingerprint(state.uav_traversable_mask),
        state_array_fingerprint(scenario.reachable_mask), tuple(sorted(controls.items())))


def _effective(initial: _Initialized, position: Cell, seed: int,
               sensor: 'DetectionModel', compatibility_id: str) -> EffectiveInputs:
    """Add target, sensor and seed to reusable initialized-state fingerprints."""
    return EffectiveInputs(compatibility_id, initial.policy, position,
        content_id('controls', dict(initial.controls, random_seed=seed)),
        content_id('sensor', asdict(sensor)), initial.initial_belief,
        initial.initial_weights, initial.target_valid_mask, initial.uav_traversable_mask,
        initial.reachable_mask)


def effective_inputs(scenario: 'PreparedScenario', config: 'SimulationConfig',
                     sensor: 'DetectionModel', position: Cell, strategy: StrategyConfig,
                     compatibility_id: str) -> EffectiveInputs:
    """Inspect one exact input condition without running a simulation."""
    return _effective(_initialize(scenario, config, position, strategy), position,
                      config.random_seed, sensor, compatibility_id)


def _compare_value(a: object, b: object, path: str) -> None:
    """Require exact equality recursively, including arrays nested in snapshots."""
    if type(a) is not type(b):
        raise EquivalenceError(f'Verification type mismatch at {path}.')
    if isinstance(a, np.ndarray):
        if state_array_fingerprint(a) != state_array_fingerprint(b):
            raise EquivalenceError(f'Verification array mismatch at {path}.')
    elif is_dataclass(a):
        for field in fields(a):
            _compare_value(getattr(a, field.name), getattr(b, field.name), f'{path}.{field.name}')
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise EquivalenceError(f'Verification length mismatch at {path}.')
        for i, (x, y) in enumerate(zip(a, b)):
            _compare_value(x, y, f'{path}[{i}]')
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise EquivalenceError(f'Verification keys mismatch at {path}.')
        for key in a:
            _compare_value(a[key], b[key], f'{path}.{key}')
    elif a != b:
        raise EquivalenceError(f'Verification value mismatch at {path}.')


def compare_results(a: 'SimulationResult', b: 'SimulationResult', *,
                    allow_snapshot_difference: bool = False) -> None:
    """Compare all result fields and summary metrics except intentional labels.

    The optional snapshot exception is only for comparing a compact run with
    its diagnostic replay, never for comparing two different named conditions.
    """
    for field in fields(a):
        name = field.name
        if name == 'strategy_name' or (allow_snapshot_difference and name == 'belief_history'):
            continue
        x, y = getattr(a, name), getattr(b, name)
        if name == 'config':
            changes = {'probability_floor': 0.0}
            if allow_snapshot_difference:
                changes.update(belief_snapshot_interval=None, snapshot_after_sweep=False)
            x, y = replace(x, **changes), replace(y, **changes)
        _compare_value(x, y, name)
    x, y = a.summary(), b.summary()
    for key in ('strategy_name', 'probability_floor'):
        del x[key]
        del y[key]
    _compare_value(x, y, 'summary')


def verify_pair(rule: str, candidate: ConditionKey, source: ConditionKey,
                scenarios: Mapping[str, 'PreparedScenario'], config: ExperimentConfig,
                expected: EffectiveInputs) -> RuleWitness:
    """Run both original names with compact settings and final-belief diagnostics.

    Compare actual compact results, then repeat with a very large snapshot
    interval to capture initial/final arrays. Confirm logging has not changed
    any physical or scalar outcome. These four executions are validation only.
    """
    from ..run_simulation import run_prepared_trial

    def run(key: ConditionKey, snapshots: bool) -> 'SimulationResult':
        map_id, target, strategy, epsilon_id, seed = key
        controls = config.simulation_config(seed)
        if snapshots:
            controls = replace(controls, belief_snapshot_interval=1_000_000_000)
        result = run_prepared_trial(scenarios[map_id], controls, config.sensor(),
            strategies=(strategy,), target_position=target,
            floor_epsilon=EPSILON_VALUES[epsilon_id]).results[0]
        if result.target_position != target or result.config.random_seed != seed:
            raise EquivalenceError(f'{rule}: actual explicit target or seed differs.')
        if state_array_fingerprint(result.initial_belief) != expected.initial_belief:
            raise EquivalenceError(f'{rule}: actual initialized belief differs from fingerprint.')
        if (state_array_fingerprint(result.target_valid_mask) != expected.target_valid_mask
                or state_array_fingerprint(result.uav_traversable_mask) != expected.uav_traversable_mask):
            raise EquivalenceError(f'{rule}: actual initialized masks differ from fingerprint.')
        return result

    try:
        a, b = run(candidate, False), run(source, False)
        compare_results(a, b)
        x, y = run(candidate, True), run(source, True)
        if not x.belief_history or not y.belief_history or any(
                history[-1].reason != 'final' for history in (x.belief_history, y.belief_history)):
            raise EquivalenceError('Missing final belief snapshot.')
        compare_results(x, y)
        compare_results(a, x, allow_snapshot_difference=True)
        compare_results(b, y, allow_snapshot_difference=True)
    except Exception as exc:
        raise EquivalenceError(f'{rule} witness failed: {candidate!r} vs {source!r}: {exc}') from exc
    return RuleWitness(rule, candidate, source, 4)


@dataclass
class _RuleGraph:
    """Internal directed forest with exact-match checks at every approved edge."""
    inputs: Mapping[ConditionKey, EffectiveInputs]
    parent: dict[ConditionKey, tuple[ConditionKey, str]]
    savings: Counter
    skipped: Counter
    witnesses: dict[str, list[tuple[ConditionKey, ConditionKey]]]

    @classmethod
    def create(cls, inputs: Mapping[ConditionKey, EffectiveInputs]) -> '_RuleGraph':
        return cls(inputs, {}, Counter(), Counter(), {rule: [] for rule in RULES})

    def root(self, key: ConditionKey) -> tuple[ConditionKey, tuple[str, ...]]:
        """Resolve a canonical name and the ordered reasons for reuse."""
        rules = []
        while key in self.parent:
            key, rule = self.parent[key]
            rules.append(rule)
        return key, tuple(rules)

    def join(self, candidate: ConditionKey, source: ConditionKey, rule: str,
             *, optional: bool = False) -> None:
        """Require exact equality; optional R8 non-no-ops remain independent."""
        if candidate == source or candidate not in self.inputs or source not in self.inputs:
            return
        if self.inputs[candidate] != self.inputs[source]:
            if optional:
                self.skipped[rule] += 1
                return
            raise EquivalenceError(f'{rule}: effective inputs differ: {candidate!r} vs {source!r}.')
        child, _ = self.root(candidate)
        root, _ = self.root(source)
        if child == root:
            return
        # For transitive joins check the roots too; never rely on names alone.
        if self.inputs[child] != self.inputs[root]:
            raise EquivalenceError(f'{rule}: transitive effective inputs differ.')
        self.parent[child] = (root, rule)
        self.savings[rule] += 1
        # Test a representative of each applied rule. For R8 cover both policies
        # and each requested nonzero epsilon if they actually occur.
        signature = (candidate[2], candidate[3]) if rule == 'R8' else None
        if not any((a[2], a[3]) == signature if signature is not None else True
                   for a, _ in self.witnesses[rule]):
            self.witnesses[rule].append((candidate, source))
        elif (rule in ('R2', 'R3') and candidate[0] != 'C0'
              and self.witnesses[rule][0][0][0] == 'C0'):
            # Prefer a genuinely corrupted map over the identity control for
            # these two policy checks, independently of any search outcome.
            self.witnesses[rule][0] = (candidate, source)


def _approved_graph(inputs: Mapping[ConditionKey, EffectiveInputs],
                    zero_free_maps: set[str]) -> _RuleGraph:
    """Apply only R2-R8, in fixed order for attributable, nonoverlapping savings."""
    graph = _RuleGraph.create(inputs)
    keys = sorted(inputs)
    for key in keys:
        m, t, s, e, seed = key
        if s == 'S5' and e == 'E0':
            graph.join(key, (m, t, 'S3', 'E0', seed), 'R2')
        if s == 'S7' and e == 'E0':
            graph.join(key, (m, t, 'S2', 'E0', seed), 'R3')
    for strategy, rule in (('S1', 'R4'), ('S4', 'R5'), ('S6', 'R6')):
        for key in keys:
            m, t, s, e, seed = key
            if s == strategy and m != 'C0':
                graph.join(key, ('C0', t, s, e, seed), rule)
    for key in keys:
        m, t, s, e, seed = key
        if m == 'C0' and s == 'S3' and e == 'E0':
            graph.join(key, (m, t, 'S1', 'E0', seed), 'R7')
    for key in keys:
        m, t, s, e, seed = key
        if m in zero_free_maps and s in ('S5', 'S7') and e != 'E0':
            base = 'S3' if s == 'S5' else 'S2'
            graph.join(key, (m, t, base, 'E0', seed), 'R8', optional=True)
    return graph


def _assemble(matrix: ExperimentMatrix, compatibility_id: str,
              inputs: Mapping[ConditionKey, EffectiveInputs], graph: _RuleGraph,
              verified: Mapping[str, tuple[RuleWitness, ...]]) -> EpisodePlan:
    """Publish only if every used rule has exactly its required witnesses."""
    for rule in RULES:
        expected = tuple(graph.witnesses[rule])
        actual = tuple((w.candidate, w.source) for w in verified.get(rule, ()))
        if actual != expected or any(w.rule != rule or w.runs != 4 for w in verified.get(rule, ())):
            raise EquivalenceError(f'{rule}: missing or inconsistent verification evidence.')
        if graph.savings[rule] and not actual:
            raise EquivalenceError(f'{rule}: savings require a passing witness.')
    by_key: dict[ConditionKey, list[ExperimentRequest]] = {}
    for request in matrix.requests:
        by_key.setdefault(request.condition_key, []).append(request)
    source_requests = {key: min(rows, key=lambda r: r.request_id) for key, rows in by_key.items()}
    root_counts: Counter = Counter()
    assignments = []
    ids: dict[ConditionKey, str] = {}
    for key in sorted(by_key):
        root, rules = graph.root(key)
        if root not in ids:
            # The canonical named scope prevents accidental merging of unapproved
            # equal fingerprints. Its root is stable across nested seed schedules.
            ids[root] = content_id('ep', dict(version=IDENTITY_VERSION,
                effective_inputs=inputs[root].fingerprint, approved_scope=root[:4]))
        root_counts[root] += len(by_key[key])
        for request in by_key[key]:
            reasons = (('R1',) if request != source_requests[key] else ()) + rules
            assignments.append(EpisodeAssignment(request.request_id, ids[root], reasons))
    episodes = tuple(PhysicalEpisode(ids[key], source_requests[key].request_id, key,
                     inputs[key], root_counts[key]) for key in sorted(ids))
    if len(set(ids.values())) != len(ids):
        raise EquivalenceError('Physical episode identifier collision.')
    summaries = tuple(RuleSummary(rule, graph.savings[rule], verified.get(rule, ()),
                                  graph.skipped[rule]) for rule in RULES)
    if len(matrix.requests) - sum(r.eliminated for r in summaries) != len(episodes):
        raise EquivalenceError('Deduplication accounting mismatch.')
    if len(assignments) != len(matrix.requests) or sum(e.request_count for e in episodes) != len(assignments):
        raise EquivalenceError('Request-to-episode accounting mismatch.')
    return EpisodePlan(matrix.experiment_id, compatibility_id, episodes,
                       tuple(sorted(assignments, key=lambda a: a.request_id)), summaries, len(by_key))


def build_episode_plan(matrix: ExperimentMatrix, reports: Iterable['PreparationReport']) -> EpisodePlan:
    """Build a verified plan. No bypass of actual runner-equivalence witnesses.

    Rebuild and compare the request matrix to reject stale reports or modified
    requests. This costs preparation analysis, not additional map generation.
    Cache initialization per map/strategy/epsilon; target and RNG seed are
    separate identity fields. All used rules require real passing witnesses.
    """
    reports = tuple(reports)
    rebuilt = build_experiment_matrix(reports, matrix.config)
    if (rebuilt.experiment_id != matrix.experiment_id or rebuilt.protocol_id != matrix.protocol_id
            or rebuilt.requests != matrix.requests or rebuilt.registry != matrix.registry):
        raise EquivalenceError('Matrix and preparation reports do not match.')
    del rebuilt
    scenarios = {r.corruption_id: r.scenario for r in reports}
    compatibility = simulator_compatibility_id()
    sensor = matrix.config.sensor()
    keys = sorted({r.condition_key for r in matrix.requests})
    cache: dict[tuple[str, str, str], _Initialized] = {}
    inputs: dict[ConditionKey, EffectiveInputs] = {}
    for key in keys:
        m, t, s, e, seed = key
        cache_key = (m, s, e)
        if cache_key not in cache:
            cache[cache_key] = _initialize(scenarios[m], matrix.config.simulation_config(seed),
                                           t, StrategyConfig(s, e))
        inputs[key] = _effective(cache[cache_key], t, seed, sensor, compatibility)
    zero_free = {m for m, scenario in scenarios.items()
                 if not np.any(scenario.target_valid_mask & (scenario.corrupted_prior == 0))}
    graph = _approved_graph(inputs, zero_free)
    counts = Counter(r.condition_key for r in matrix.requests)
    graph.savings['R1'] = len(matrix.requests) - len(keys)
    if graph.savings['R1']:
        key = next(key for key in keys if counts[key] > 1)
        graph.witnesses['R1'].append((key, key))
    verified = {rule: tuple(verify_pair(rule, a, b, scenarios, matrix.config, inputs[a])
                            for a, b in graph.witnesses[rule]) for rule in RULES}
    return _assemble(matrix, compatibility, inputs, graph, verified)


def main() -> None:
    """Verify equivalence and print planned workload; never execute the pilot."""
    import argparse
    from .preparation_diagnostics import prepare_diagnostics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed-schedule', choices=('pilot', 'controlled', 'extended'), default='pilot')
    parser.add_argument('--log-belief-entropy', action='store_true')
    args = parser.parse_args()
    reports = prepare_diagnostics()
    matrix = build_experiment_matrix(reports, ExperimentConfig(args.seed_schedule, args.log_belief_entropy))
    plan = build_episode_plan(matrix, reports)
    print(f'Experiment ID: {plan.experiment_id}')
    print(f'Simulator compatibility ID: {plan.compatibility_id}')
    print(f'Total analysis requests: {len(plan.assignments)}')
    print(f'Unique named conditions: {plan.unique_named_conditions}')
    for rule in plan.rules:
        print(f'{rule.rule}: {rule.eliminated} eliminated | {rule.status} | '
              f'{len(rule.witnesses)} witnesses | {rule.skipped_exact_mismatch} exact mismatches retained')
    print(f'Unique physical episodes: {len(plan.episodes)}')
    print(f'Validation-only simulations: {plan.verification_runs}')
    print('Pilot execution: not started')


if __name__ == '__main__':
    main()
