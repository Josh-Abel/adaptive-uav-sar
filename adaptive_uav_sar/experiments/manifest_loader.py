"""Read and validate an existing Phase 6 plan without executing search missions.

Reuse the v1 deterministic exporter and identity graph rather than maintain a
second schema or deduplication algorithm. Stored witness records are evidence
from the original export, not new simulation comparisons or signatures.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from .episode_identity import EpisodePlan, ConditionKey
    from .experiment_matrix import ExperimentMatrix
    from ..scenario_preparation import PreparedScenario

CONFIG_NAME = 'experiment_config.json'
ARTIFACT_NAMES = (
    CONFIG_NAME, 'target_registry.csv', 'target_provenance.csv',
    'matched_targets.csv', 'manifest.csv', 'episode_plan.csv',
    'skipped_scenarios.csv', 'equivalence_report.json', 'workload_summary.json',
)


class ManifestValidationError(ValueError):
    """The archived plan cannot safely be executed in this environment."""


@dataclass(frozen=True)
class ValidatedManifest:
    """Validated typed plan, prepared scenarios and exact original file bytes.

    Later execution must use these captured bytes when copying inputs, rather
    than rereading potentially changed files from the original directory.
    """
    matrix: ExperimentMatrix
    plan: EpisodePlan
    scenarios: Mapping[str, PreparedScenario]
    artifacts: Mapping[str, bytes]
    manifest_digest: str


def _strict_json(data: bytes) -> dict:
    """Reject duplicate object keys and nonstandard JSON constants."""
    def pairs(items: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in items:
            if key in result:
                raise ManifestValidationError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result

    def invalid(value: str) -> None:
        raise ManifestValidationError(f'Invalid JSON constant: {value}')

    value = json.loads(data.decode('utf-8'), object_pairs_hook=pairs,
                       parse_constant=invalid)
    if not isinstance(value, dict):
        raise ManifestValidationError('Expected a JSON object.')
    return value


def read_artifacts(directory: Path) -> tuple[dict[str, bytes], dict]:
    """Capture required files and verify their recorded digests, without simulation imports.

    This is only the first validation layer; it does not authorize execution.
    Unrelated directory entries are ignored, including macOS metadata files.
    """
    try:
        directory = Path(directory)
        data = {name: (directory / name).read_bytes() for name in ARTIFACT_NAMES}
        config = _strict_json(data[CONFIG_NAME])
        if config.get('schema_version') != 'phase6-manifest-v1':
            raise ManifestValidationError('Unsupported manifest schema version.')
        checksums = config.get('file_sha256')
        if not isinstance(checksums, dict) or set(checksums) != set(ARTIFACT_NAMES) - {CONFIG_NAME}:
            raise ManifestValidationError('Missing or unexpected checksum entries.')
        for name, digest in checksums.items():
            if sha256(data[name]).hexdigest() != digest:
                raise ManifestValidationError(f'Checksum mismatch: {name}')
        return data, config
    except ManifestValidationError:
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise ManifestValidationError(f'Cannot read manifest artifacts: {exc}') from exc


def _condition(value: object) -> ConditionKey:
    """Convert a stored witness's JSON array to its immutable condition key."""
    if not isinstance(value, list) or len(value) != 5:
        raise ManifestValidationError('Invalid witness condition.')
    corruption, position, strategy, epsilon, seed = value
    if (not isinstance(position, list) or len(position) != 2
            or any(type(x) is not int for x in position)
            or type(seed) is not int
            or any(type(x) is not str for x in (corruption, strategy, epsilon))):
        raise ManifestValidationError('Invalid witness condition types.')
    return corruption, tuple(position), strategy, epsilon, seed


def _reconstruct_plan(matrix: ExperimentMatrix, reports: tuple, compatibility: str,
                      evidence: dict) -> EpisodePlan:
    """Recheck every named effective input and all approved graph edges.

    These private v1 helpers are deliberately reused unchanged. Assembly
    checks archived witness keys against the regenerated representative pairs;
    unlike build_episode_plan(), this path never calls verify_pair().
    """
    import numpy as np
    from .episode_identity import (RULES, RuleWitness, _initialize, _effective,
                                   _approved_graph, _assemble)
    from .experiment_config import StrategyConfig

    scenarios = {r.corruption_id: r.scenario for r in reports}
    counts = Counter(r.condition_key for r in matrix.requests)
    sensor = matrix.config.sensor()
    cache = {}
    inputs = {}
    for key in sorted(counts):
        m, target, strategy, epsilon, seed = key
        cache_key = (m, strategy, epsilon)
        if cache_key not in cache:
            cache[cache_key] = _initialize(scenarios[m], matrix.config.simulation_config(seed),
                                           target, StrategyConfig(strategy, epsilon))
        inputs[key] = _effective(cache[cache_key], target, seed, sensor, compatibility)
    zero_free = {m for m, scenario in scenarios.items()
                 if not np.any(scenario.target_valid_mask & (scenario.corrupted_prior == 0))}
    graph = _approved_graph(inputs, zero_free)
    graph.savings['R1'] = len(matrix.requests) - len(counts)
    if graph.savings['R1']:
        key = next(k for k in sorted(counts) if counts[k] > 1)
        graph.witnesses['R1'].append((key, key))
    rules = evidence['rules']
    if not isinstance(rules, list) or tuple(r['rule'] for r in rules) != RULES:
        raise ManifestValidationError('Invalid equivalence rule sequence.')
    witnesses = {}
    for rule in rules:
        records = []
        for w in rule['witnesses']:
            if type(w['runs']) is not int or w['runs'] != 4:
                raise ManifestValidationError('Invalid witness run count.')
            records.append(RuleWitness(w['rule'], _condition(w['candidate']),
                                       _condition(w['source']), w['runs']))
        witnesses[rule['rule']] = tuple(records)
    return _assemble(matrix, compatibility, inputs, graph, witnesses)


def load_manifest(directory: Path) -> ValidatedManifest:
    """Validate all nine v1 artifacts against current code and exact runtime.

    A canonical re-export in a temporary directory validates every field,
    header, row, identity, checksum and witness record. The original plan is
    never modified. Noncanonical formatting is intentionally rejected too.
    No search simulation or new equivalence witness is executed.
    """
    from .episode_identity import EquivalenceError, simulator_compatibility_id
    from .experiment_config import ExperimentConfig
    from .experiment_matrix import build_experiment_matrix
    from .manifest import export_manifest
    from .preparation_diagnostics import prepare_diagnostics

    data, config = read_artifacts(directory)
    try:
        compatibility = simulator_compatibility_id()
        if config.get('compatibility_id') != compatibility:
            raise ManifestValidationError('Simulator compatibility mismatch; regenerate the manifest in the intended execution environment.')
        settings = ExperimentConfig(**config['experiment'])
        reports = prepare_diagnostics()
        matrix = build_experiment_matrix(reports, settings)
        if (matrix.experiment_id != config.get('experiment_id')
                or matrix.protocol_id != config.get('protocol_id')):
            raise ManifestValidationError('Regenerated experiment or protocol identity mismatch.')
        plan = _reconstruct_plan(matrix, reports, compatibility,
                                 _strict_json(data['equivalence_report.json']))
        # The exporter already owns the v1 schemas, diagnostics and ordering.
        # Comparing full bytes also rejects edits with recomputed checksums.
        with TemporaryDirectory(prefix='sar-manifest-validation-') as tmp:
            expected = export_manifest(matrix, plan, reports, Path(tmp) / 'expected')
            for name in (*ARTIFACT_NAMES[1:], CONFIG_NAME):
                if (expected / name).read_bytes() != data[name]:
                    raise ManifestValidationError(f'Canonical artifact mismatch: {name}')
        return ValidatedManifest(matrix, plan,
            MappingProxyType({r.corruption_id: r.scenario for r in reports}),
            MappingProxyType(data), sha256(data[CONFIG_NAME]).hexdigest())
    except ManifestValidationError:
        raise
    except (EquivalenceError, OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        raise ManifestValidationError(f'Manifest validation failed: {exc}') from exc


def main() -> None:
    """Validation-only CLI; the batch execution CLI belongs to a later step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-dir', type=Path, required=True)
    args = parser.parse_args()
    try:
        validated = load_manifest(args.manifest_dir)
    except ManifestValidationError as exc:
        parser.exit(1, f'Validation failed: {exc}\n')
    print(f'Experiment ID: {validated.matrix.experiment_id}')
    print(f'Analysis requests: {len(validated.matrix.requests)}')
    print(f'Unique physical episodes: {len(validated.plan.episodes)}')
    print(f'Archived validation-only simulations: {validated.plan.verification_runs}')
    print('Manifest validation: passed')
    print('Search simulations executed by loader: 0')


if __name__ == '__main__':
    main()
