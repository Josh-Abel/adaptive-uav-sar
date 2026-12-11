"""Exact-input identity, restricted reuse, fail-closed behavior and real witnesses."""
from collections import Counter
from dataclasses import FrozenInstanceError, dataclass, replace
import unittest
from unittest.mock import patch

import numpy as np

from adaptive_uav_sar.experiments.experiment_config import ExperimentConfig, StrategyConfig
from adaptive_uav_sar.experiments.experiment_matrix import build_experiment_matrix
from adaptive_uav_sar.experiments.episode_identity import (
    EffectiveInputs, EquivalenceError, RuleWitness, _approved_graph, _assemble,
    _compare_value, _effective, _Initialized, build_episode_plan, effective_inputs,
    simulator_compatibility_id, state_array_fingerprint, verify_pair,
)
from adaptive_uav_sar.simulation.detection_model import DetectionModel
import test_experiment_matrix as fixtures


def key(map_id='C0', strategy='S3', epsilon='E0', seed=1000, target=(0, 1)):
    """Construct a small deterministic named-condition test key."""
    return (map_id, target, strategy, epsilon, seed)


def inputs(policy='adaptive', position=(0, 1), controls='controls', prior='belief'):
    """Synthetic fingerprint record for graph-only tests, not simulator evidence."""
    return EffectiveInputs('compat', policy, position, controls, 'sensor', prior,
                           'weights', 'valid', 'traversable', 'reachable')


class TestEpisodeIdentityGraph(unittest.TestCase):
    def test_array_layout(self):
        # Even a layout change can alter floating-point reduction order.
        a = np.array([[.1, .2], [.3, .4]])
        self.assertEqual(state_array_fingerprint(a), state_array_fingerprint(a.copy()))
        self.assertNotEqual(state_array_fingerprint(a), state_array_fingerprint(np.asfortranarray(a)))
        b = a.copy()
        b[0, 0] = np.nextafter(b[0, 0], 1.)
        self.assertNotEqual(state_array_fingerprint(a), state_array_fingerprint(b))

    def test_transitive_rules(self):
        # E0 support control can ultimately resolve to the correct-prior baseline.
        a, b, c = key(strategy='S5'), key(), key(strategy='S1')
        g = _approved_graph({k: inputs() for k in (a, b, c)}, set())
        self.assertEqual(g.root(a), (c, ('R2', 'R7')))
        self.assertEqual(g.root(b), (c, ('R7',)))
        self.assertEqual(g.savings, {'R2': 1, 'R7': 1})

    def test_fixed_floor_control(self):
        # S7 at E0 aliases fixed S2, not adaptive S3.
        a, b = key('C1', 'S7'), key('C1', 'S2')
        g = _approved_graph({a: inputs('fixed'), b: inputs('fixed')}, set())
        self.assertEqual(g.root(a), (b, ('R3',)))

    def test_cross_map_baselines(self):
        # The three approved cross-map controls each retain their own policy label.
        values = {}
        for s, p in (('S1', 'adaptive'), ('S4', 'adaptive-uniform'), ('S6', 'coverage')):
            for m in ('C0', 'C1', 'C6'):
                values[key(m, s)] = inputs(p)
        g = _approved_graph(values, set())
        for s, rule in (('S1','R4'), ('S4','R5'), ('S6','R6')):
            self.assertEqual(g.root(key('C6', s)), (key('C0', s), (rule,)))
            self.assertEqual(g.savings[rule], 2)

    def test_no_unapproved_alias(self):
        # Equal fingerprints do not authorize arbitrary cross-map or policy reuse.
        values = {key('C1', 'S3'): inputs(), key('C2', 'S3'): inputs(),
                  key('C1','S5','E1'): inputs(), key('C1','S5','E2'): inputs(),
                  key('C1','S4'): inputs(), key('C1','S1'): inputs()}
        graph = _approved_graph(values, set())
        self.assertFalse(graph.parent)

    def test_required_mismatch(self):
        # Every approved edge compares actual signatures, not just labels.
        a, b = key('C1','S5'), key('C1','S3')
        for field, value in (('initial_belief','changed'), ('initial_weights','changed'),
                ('policy','fixed'), ('position',(1,1)), ('controls_id','changed'),
                ('sensor_id','changed'), ('target_valid_mask','changed'),
                ('uav_traversable_mask','changed'), ('reachable_mask','changed'),
                ('compatibility_id','changed')):
            with self.subTest(field=field), self.assertRaisesRegex(EquivalenceError, 'R2'):
                _approved_graph({a: inputs(), b: replace(inputs(), **{field:value})}, set())

    def test_no_cross_seed_or_target(self):
        # Even synthetic equal signatures cannot join different targets/seeds by rule.
        a, b = key('C1','S5'), key('C1','S3',seed=1001)
        c = key('C1','S3',target=(1,1))
        self.assertFalse(_approved_graph({k: inputs() for k in (a,b,c)}, set()).parent)

    def test_zero_free_optional(self):
        # R8 joins only explicitly zero-free maps and only exact no-ops.
        a, b, c = key('C1','S5','E1'), key('C1','S3'), key('C1','S5','E2')
        d = key('C2','S5','E1'); e = key('C2','S3')
        g = _approved_graph({a: inputs(), b: inputs(), c: inputs(prior='different'),
                             d: inputs(), e: inputs()}, {'C1'})
        self.assertEqual(g.root(a), (b, ('R8',)))
        self.assertEqual(g.root(c), (c, ()))
        self.assertEqual(g.root(d), (d, ()))
        self.assertEqual(g.skipped['R8'], 1)
        self.assertEqual(g.savings['R8'], 1)

    def test_effective_controls(self):
        # Position, RNG seed, sensor and execution controls affect fingerprints.
        i = _Initialized('adaptive','belief','weights','valid','traversable','reachable',
                         (('search_budget',20.), ('start_position',(0,0))))
        base = _effective(i,(0,1),1000,DetectionModel(.8),'compat')
        alternatives = [_effective(i,(1,1),1000,DetectionModel(.8),'compat'),
                        _effective(i,(0,1),1001,DetectionModel(.8),'compat'),
                        _effective(i,(0,1),1000,DetectionModel(.7),'compat'),
                        _effective(replace(i,controls=(('search_budget',21.),)),
                                   (0,1),1000,DetectionModel(.8),'compat')]
        self.assertTrue(all(x.fingerprint != base.fingerprint for x in alternatives))

    def test_exact_result_comparison(self):
        # Nested event/snapshot arrays and scalar metrics must compare exactly.
        @dataclass(frozen=True)
        class Snapshot:
            values: np.ndarray
        a = {'snapshots': (Snapshot(np.array([[.25,.75]])),), 'updates': 1}
        _compare_value(a,a,'result')
        with self.assertRaisesRegex(EquivalenceError,'snapshots'):
            _compare_value(a, {'snapshots':(Snapshot(np.array([[.2,.8]])),),'updates':1}, 'result')
        with self.assertRaisesRegex(EquivalenceError,'updates'):
            _compare_value(a, {**a,'updates':2}, 'result')


class TestEpisodePlanAssembly(unittest.TestCase):
    def setUp(self):
        # Use the previous step's actual matrix expansion with synthetic regional
        # fixtures. Graph signatures are intentionally synthetic in this class.
        self.fixture = fixtures.TestExperimentMatrix()
        self.fixture.setUp()

    def prepare(self, config=None):
        matrix = self.fixture.build(config)
        keys = sorted({r.condition_key for r in matrix.requests})
        signatures = {}
        for m,t,s,e,seed in keys:
            policy = 'fixed' if s in ('S2','S7') else 'coverage' if s == 'S6' else 'adaptive'
            prior = ('truth' if s == 'S1' or (m == 'C0' and s in ('S3','S5') and e == 'E0')
                     else 'uniform' if s in ('S4','S6') else f'{m}-{e}')
            signatures[m,t,s,e,seed] = inputs(policy,t,str(seed),prior)
        graph = _approved_graph(signatures, set())
        counts = Counter(r.condition_key for r in matrix.requests)
        graph.savings['R1'] = len(matrix.requests)-len(keys)
        if graph.savings['R1']:
            k = next(k for k in keys if counts[k] > 1)
            graph.witnesses['R1'].append((k,k))
        # Evidence is a test fixture for assembly only; production calls the real
        # verify_pair before it can reach this private assembly function.
        witnesses = {rule: tuple(RuleWitness(rule,a,b,4) for a,b in pairs)
                     for rule,pairs in graph.witnesses.items()}
        return matrix, signatures, graph, witnesses

    def test_complete_direct_links(self):
        # Preserve every analysis row and refer directly to one canonical episode.
        m, i, g, w = self.prepare()
        p = _assemble(m,'compat',i,g,w)
        self.assertEqual({a.request_id for a in p.assignments},{r.request_id for r in m.requests})
        self.assertEqual({a.source_episode_id for a in p.assignments},{e.episode_id for e in p.episodes})
        self.assertEqual(sum(e.request_count for e in p.episodes),len(m.requests))
        self.assertEqual(len(m.requests)-len(p.episodes),sum(r.eliminated for r in p.rules))
        links = {a.request_id:a for a in p.assignments}
        for episode in p.episodes:
            self.assertEqual(links[episode.source_request_id].source_episode_id,episode.episode_id)
            self.assertFalse(links[episode.source_request_id].reuse_rules)

    def test_missing_witness_rejected(self):
        # No verified plan may be published if even one used rule lacks evidence.
        m,i,g,w = self.prepare()
        w.pop('R2')
        with self.assertRaisesRegex(EquivalenceError,'R2'):
            _assemble(m,'compat',i,g,w)

    def test_stable_nested_schedule(self):
        # Pilot physical IDs and links remain stable in the controlled scope.
        m,i,g,w = self.prepare(); a = _assemble(m,'compat',i,g,w)
        m,i,g,w = self.prepare(ExperimentConfig('controlled')); b = _assemble(m,'compat',i,g,w)
        self.assertEqual({e.episode_id for e in a.episodes},
                         {e.episode_id for e in b.episodes if e.condition_key[-1]<1003})
        self.assertTrue(set(a.assignments).issubset(b.assignments))

    def test_immutable(self):
        # A published plan and its episode records are immutable.
        m,i,g,w = self.prepare(); plan = _assemble(m,'compat',i,g,w)
        with self.assertRaises(FrozenInstanceError):
            plan.episodes[0].request_count = 0

    def test_stale_matrix_fails_before_execution(self):
        # Validate the original matrix against the supplied maps before simulation.
        matrix = self.fixture.build()
        with patch('adaptive_uav_sar.experiments.episode_identity.build_experiment_matrix',
                   return_value=replace(matrix,experiment_id='different')):
            with self.assertRaisesRegex(EquivalenceError,'do not match'):
                build_episode_plan(matrix,self.fixture.fixture.reports)


class TestRealEpisodeIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from adaptive_uav_sar.experiments.preparation_diagnostics import prepare_diagnostics
        cls.reports = prepare_diagnostics()
        cls.matrix = build_experiment_matrix(cls.reports)
        cls.plan = build_episode_plan(cls.matrix,cls.reports)

    def test_real_counts(self):
        # Exact expected savings from the previously validated pilot matrix.
        self.assertEqual(len(self.plan.assignments),22380)
        self.assertEqual(self.plan.unique_named_conditions,11109)
        self.assertEqual(len(self.plan.episodes),6654)
        self.assertEqual({r.rule:r.eliminated for r in self.plan.rules},
                         {'R1':11271,'R2':945,'R3':945,'R4':810,'R5':810,
                          'R6':810,'R7':135,'R8':0})

    def test_real_verified_rules(self):
        # All applied rules have actual compact and full-belief witnesses.
        self.assertEqual(self.plan.verification_runs,28)
        for r in self.plan.rules:
            self.assertEqual(r.status,'verified' if r.rule != 'R8' else 'not_applicable')
            self.assertEqual(len(r.witnesses),1 if r.rule != 'R8' else 0)

    def test_real_request_links(self):
        # Every request resolves to a physical source; no aliases are lost.
        links = {a.request_id:a.source_episode_id for a in self.plan.assignments}
        self.assertEqual(set(links),{r.request_id for r in self.matrix.requests})
        self.assertEqual(set(links.values()),{e.episode_id for e in self.plan.episodes})
        self.assertEqual(sum(e.request_count for e in self.plan.episodes),22380)

    def test_real_changed_inputs(self):
        # Real state initialization must distinguish target, seed, sensor, budget,
        # strategy class and a nonzero floor that genuinely adds support.
        scenario = self.reports[1].scenario
        config = self.matrix.config.simulation_config()
        sensor = self.matrix.config.sensor()
        pos, other = [t.position for t in self.matrix.registry.targets[:2]]
        compatibility = self.plan.compatibility_id
        def fingerprint(c=config,s=sensor,t=pos,strategy=StrategyConfig('S3')):
            return effective_inputs(scenario,c,s,t,strategy,compatibility).fingerprint
        base = fingerprint()
        for alternative in (fingerprint(t=other),fingerprint(c=replace(config,random_seed=1001)),
                fingerprint(c=replace(config,search_budget=config.search_budget+1)),
                fingerprint(s=DetectionModel(.7)),fingerprint(strategy=StrategyConfig('S2')),
                fingerprint(strategy=StrategyConfig('S5','E1'))):
            self.assertNotEqual(base,alternative)


class TestRealZeroFreeFloor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from adaptive_uav_sar.scenario_preparation import prepare_scenario
        from adaptive_uav_sar.simulation.config import SimulationConfig

        class TinyConfig(ExperimentConfig):
            """Small actual runner fixture, with the same compact logging semantics."""
            def simulation_config(self,sensor_seed=None):
                return SimulationConfig(search_budget=30.,start_position=(0,0),regions_per_axis=2,
                    random_seed=1000 if sensor_seed is None else sensor_seed,
                    snapshot_after_sweep=False,log_belief_checkpoints=True)
        cls.config = TinyConfig()
        cls.scenario = prepare_scenario(np.full((4,4),1/16),cls.config.simulation_config(),
                                        corruption='spatial_displacement',alpha=0.,mode='wrap')
        cls.compatibility = simulator_compatibility_id()

    def test_real_noop_floor_both_policies(self):
        # Verify R8 for all three positive epsilons, both floor policy variants.
        target=(3,3); controls=self.config.simulation_config(); sensor=self.config.sensor()
        for floor,base in (('S5','S3'),('S7','S2')):
            for epsilon in ('E1','E2','E3'):
                with self.subTest(floor=floor,epsilon=epsilon):
                    a=effective_inputs(self.scenario,controls,sensor,target,
                                       StrategyConfig(floor,epsilon),self.compatibility)
                    b=effective_inputs(self.scenario,controls,sensor,target,
                                       StrategyConfig(base),self.compatibility)
                    self.assertEqual(a,b)
                    witness=verify_pair('R8',key('C0',floor,epsilon,target=target),
                        key('C0',base,target=target),{'C0':self.scenario},self.config,a)
                    self.assertEqual(witness.runs,4)

    def test_real_zero_free_normalization_difference(self):
        # A zero-free prior can still change through floor preprocessing's
        # normalization; the raw initialized arrays must keep it independent.
        scenario=replace(self.scenario,corrupted_prior=self.scenario.corrupted_prior*(1+1e-9))
        controls=self.config.simulation_config(); sensor=self.config.sensor(); target=(3,3)
        a=effective_inputs(scenario,controls,sensor,target,StrategyConfig('S3'),self.compatibility)
        b=effective_inputs(scenario,controls,sensor,target,StrategyConfig('S5','E1'),self.compatibility)
        self.assertNotEqual(a,b)
        graph=_approved_graph({key('C0','S3',target=target):a,
                              key('C0','S5','E1',target=target):b},{'C0'})
        self.assertFalse(graph.parent)
        self.assertEqual(graph.skipped['R8'],1)


if __name__ == '__main__':
    unittest.main()
