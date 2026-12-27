"""Read-only loader for the seven archived Phase 6 reference files."""
import csv
import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from ..simulation.config import SimulationConfig
from ..simulation.detection_model import DetectionModel

POLICIES = ('S2', 'S3', 'C-A', 'C-B', 'C-C')
MAPS = tuple(f'C{i}' for i in range(7))
SEEDS = tuple(range(1000, 1030))
# Exact config and audit supplied for this study. These anchor the four CSV hashes.
CONFIG_SHA = 'f99743c8c7ed7f5606e688dd14e482418c907afb4e5437f732138c643a08a245'
AUDIT_SHA = '20d5807d11438413b2a0ab051b65d55389ce2c093a71901b8cc1c062ce27a932'


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


@dataclass(frozen=True)
class Case:
    map_id: str
    target_id: str
    row: int
    col: int
    seed: int

    @property
    def case_id(self):
        return f'{self.map_id}_{self.target_id}_{self.seed}'


@dataclass
class Study:
    config: SimulationConfig
    sensor: DetectionModel
    maps: dict
    cases: tuple
    baselines: dict
    provenance: dict


def _cases(registry, matched):
    targets = {}
    for row in registry:
        tid = row['target_id']
        require(tid not in targets, 'Duplicate target ID')
        targets[tid] = (int(row['row']), int(row['col']))
    require(len(set(targets.values())) == len(targets) == 45, 'Expected 45 coordinates')
    pairs = set()
    for row in matched:
        key = row['corruption_id'], row['target_id']
        require(key not in pairs and targets.get(key[1]) == (int(row['row']), int(row['col'])),
                'Duplicate pair or inconsistent coordinates')
        pairs.add(key)
    require(pairs == set(product(MAPS, targets)), 'Incomplete map-target grid')
    return tuple(Case(m, t, *targets[t], s) for m, t, s in product(MAPS, sorted(targets), SEEDS))


def _baselines(records, cases):
    expected = {(c.map_id, c.target_id, c.seed): c for c in cases}
    refs = {}
    for row in records:
        if (row['group'], row['epsilon_id']) != ('B', 'E0') or row['strategy'] not in ('S2', 'S3'):
            continue
        case = expected.get((row['corruption_id'], row['target_id'], int(row['sensor_seed'])))
        require(case is not None and (case.row, case.col) == (int(row['row']), int(row['col']))
                and row['execution_status'] == 'completed' and row['result_available'] == 'True',
                'Invalid Group B baseline')
        key = (case.case_id, row['strategy'])
        values = {k: row[k] for k in ('source_episode_id', 'termination_reason', 'success',
                  'distance_traveled', 'target_cell_observation_count', 'completed_sweeps',
                  'first_target_cell_observation_distance', 'observation_count', 'failure_class')}
        # Multiple scenario labels for the same flight are counted once.
        require(refs.setdefault(key, values) == values, f'Conflicting baseline {key}')
    require(len(refs) == 2 * len(cases), 'Missing historical S2/S3 outcomes')
    return refs


def _maps(path, prepared):
    arrays = {}
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            a = archive[key]
            header = json.dumps([a.dtype.str, a.shape], separators=(',', ':')).encode()
            require(a.shape == (100, 100) and sha256(header + b'\0' + a.tobytes()).hexdigest() == key,
                    'Invalid map or mask fingerprint')
            a.setflags(write=False)
            arrays[key] = a
    require(set(arrays) == {k for m in prepared.values() for k in m['arrays'].values()},
            'Unexpected shared arrays')
    return {m: tuple(arrays[prepared[m]['arrays'][k]] for k in
                     ('corrupted_prior', 'target_valid_mask', 'uav_traversable_mask')) for m in MAPS}


def load_study(root: Path):
    run = root / 'phase6_controlled_execution'
    inputs = run / 'inputs'
    hashes = {}

    def check(path, expected):
        hashes[path.name] = digest(path)
        require(hashes[path.name] == expected, f'Historical file differs: {path}')
        return path

    cfg = json.loads(check(inputs / 'experiment_config.json', CONFIG_SHA).read_bytes())
    audit = json.loads(check(root / 'phase6_controlled_audit.json', AUDIT_SHA).read_bytes())
    require(audit['status'] == 'passed' and all(audit[k] == cfg[k] for k in
            ('experiment_id', 'compatibility_id')), 'Historical audit mismatch')
    for name in ('target_registry.csv', 'matched_targets.csv', 'manifest.csv'):
        check(inputs / name, cfg['file_sha256'][name])
    analysis = check(run / 'exports/analysis_results.csv', audit['file_sha256']['analysis_results.csv'])
    require(tuple(cfg['sensor_seeds']) == SEEDS and set(cfg['prepared_maps']) == set(MAPS),
            'Unexpected seeds or maps')
    settings = dict(cfg['simulation_config'])
    settings['start_position'] = tuple(settings['start_position'])
    config = SimulationConfig(**settings)
    sensor = DetectionModel(**cfg['sensor'])
    require(config.probability_floor == 0 and config.detect_during_transit
            and config.update_belief_during_transit and config.search_budget == 20000
            and sensor.P_D == .8, 'Unexpected simulation settings')
    cases = _cases(rows(inputs / 'target_registry.csv'), rows(inputs / 'matched_targets.csv'))
    path = run / 'scenarios/shared_maps.npz'
    maps = _maps(path, cfg['prepared_maps'])
    hashes[path.name] = digest(path)
    refs = _baselines(rows(analysis), cases)
    return Study(config, sensor, maps, cases, refs,
                 dict(experiment_id=cfg['experiment_id'], historical_compatibility=cfg['compatibility_id'],
                      files=hashes, arrays={m: cfg['prepared_maps'][m]['arrays'] for m in MAPS}))
