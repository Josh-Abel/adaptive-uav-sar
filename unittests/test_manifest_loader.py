"""Test read-only manifest validation and rejection of altered plans."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from adaptive_uav_sar.experiments.manifest_loader import (
    ARTIFACT_NAMES, ManifestValidationError, read_artifacts, load_manifest,
)


class TestArtifactIntegrity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ARTIFACT_NAMES[1:]:
            (self.root / name).write_bytes(b'fixture\n')
        self.config = dict(schema_version='phase6-manifest-v1', file_sha256={
            name: sha256((self.root / name).read_bytes()).hexdigest()
            for name in ARTIFACT_NAMES[1:]})
        self.write_config()

    def write_config(self):
        (self.root / ARTIFACT_NAMES[0]).write_text(json.dumps(self.config))

    def test_capture(self):
        # Capture exact bytes without mutating inputs; unrelated files are ignored.
        (self.root / '.DS_Store').write_bytes(b'extra')
        data, config = read_artifacts(self.root)
        self.assertEqual(set(data), set(ARTIFACT_NAMES))
        self.assertEqual(config, self.config)
        self.assertEqual(data['manifest.csv'], b'fixture\n')

    def test_missing_file(self):
        # Required artifacts cannot be omitted.
        (self.root / 'episode_plan.csv').unlink()
        with self.assertRaises(ManifestValidationError):
            read_artifacts(self.root)

    def test_bad_checksum(self):
        # Reject altered bytes before preparing any maps.
        (self.root / 'manifest.csv').write_bytes(b'changed')
        with self.assertRaisesRegex(ManifestValidationError, 'Checksum mismatch'):
            read_artifacts(self.root)

    def test_checksum_inventory(self):
        # Reject missing or extraneous digest entries.
        self.config['file_sha256'].pop('manifest.csv')
        self.write_config()
        with self.assertRaisesRegex(ManifestValidationError, 'checksum entries'):
            read_artifacts(self.root)

    def test_schema(self):
        # Unsupported schema versions are never accepted.
        self.config['schema_version'] = 'future'
        self.write_config()
        with self.assertRaisesRegex(ManifestValidationError, 'schema version'):
            read_artifacts(self.root)

    def test_duplicate_json_keys(self):
        # Ambiguous JSON metadata must fail before interpretation.
        (self.root / ARTIFACT_NAMES[0]).write_text('{"a": 1, "a": 2}')
        with self.assertRaisesRegex(ManifestValidationError, 'Duplicate JSON key'):
            read_artifacts(self.root)

    def test_nonfinite_json(self):
        # JSON constants must use strict serialization.
        (self.root / ARTIFACT_NAMES[0]).write_text('{"a": NaN}')
        with self.assertRaisesRegex(ManifestValidationError, 'Invalid JSON constant'):
            read_artifacts(self.root)


class TestRealManifestLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Generate an authentic local manifest once, with its real witnesses.
        # These are verification-only simulations, not pilot episodes.
        from adaptive_uav_sar.experiments.preparation_diagnostics import prepare_diagnostics
        from adaptive_uav_sar.experiments.experiment_matrix import build_experiment_matrix
        from adaptive_uav_sar.experiments.episode_identity import build_episode_plan
        from adaptive_uav_sar.experiments.manifest import export_manifest
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        reports = prepare_diagnostics()
        cls.matrix = build_experiment_matrix(reports)
        cls.plan = build_episode_plan(cls.matrix, reports)
        cls.original = export_manifest(cls.matrix, cls.plan, reports, cls.root / 'original')

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / 'plan'
        shutil.copytree(self.original, self.directory)
        # Prohibit any new searches or witness runs during loading.
        for target in ('adaptive_uav_sar.run_simulation.run_prepared_trial',
                       'adaptive_uav_sar.simulation.simulator.Simulator.run',
                       'adaptive_uav_sar.experiments.episode_identity.verify_pair'):
            guard = patch(target, side_effect=AssertionError('Search during loading'))
            guard.start()
            self.addCleanup(guard.stop)

    def rewrite_json(self, name, change):
        path = self.directory / name
        obj = json.loads(path.read_text())
        change(obj)
        path.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
        if name != ARTIFACT_NAMES[0]:
            self.rehash(name)

    def rehash(self, name):
        path = self.directory / ARTIFACT_NAMES[0]
        config = json.loads(path.read_text())
        config['file_sha256'][name] = sha256((self.directory / name).read_bytes()).hexdigest()
        path.write_text(json.dumps(config, indent=2, sort_keys=True) + '\n')

    def test_real_load(self):
        # Restore the exact authentic plan and ensure all source files remain untouched.
        validated = load_manifest(self.directory)
        self.assertEqual(validated.matrix, self.matrix)
        self.assertEqual(validated.plan, self.plan)
        self.assertEqual(len(validated.plan.episodes), 6654)
        self.assertEqual(len(validated.matrix.requests), 22380)
        self.assertEqual(len(validated.scenarios), 7)
        for name in ARTIFACT_NAMES:
            self.assertEqual(validated.artifacts[name], (self.directory / name).read_bytes())
        with self.assertRaises(TypeError):
            validated.scenarios['C0'] = None
        with self.assertRaises(TypeError):
            validated.artifacts['manifest.csv'] = b'bad'

    def test_compatibility(self):
        # Runtime incompatibility stops validation before preparing scenarios.
        self.rewrite_json(ARTIFACT_NAMES[0], lambda d: d.update(compatibility_id='wrong'))
        with patch('adaptive_uav_sar.experiments.preparation_diagnostics.prepare_diagnostics',
                   side_effect=AssertionError('Prepared before compatibility check')):
            with self.assertRaisesRegex(ManifestValidationError, 'compatibility mismatch'):
                load_manifest(self.directory)

    def test_protocol_id(self):
        # Recomputed identities must agree with the archived protocol.
        self.rewrite_json(ARTIFACT_NAMES[0], lambda d: d.update(protocol_id='wrong'))
        with self.assertRaisesRegex(ManifestValidationError, 'identity mismatch'):
            load_manifest(self.directory)

    def test_map_fingerprint(self):
        # A changed map fingerprint is rejected even with intact CSV files.
        self.rewrite_json(ARTIFACT_NAMES[0], lambda d: d['prepared_maps']['C0']['arrays'].update(ground_truth='wrong'))
        with self.assertRaisesRegex(ManifestValidationError, 'Canonical artifact mismatch'):
            load_manifest(self.directory)

    def test_rehashed_request(self):
        # Recomputed checksums do not legitimize an altered request label.
        name = 'manifest.csv'
        path = self.directory / name
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        rows[0]['source_episode_id'] = 'wrong'
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        self.rehash(name)
        with self.assertRaisesRegex(ManifestValidationError, 'manifest.csv'):
            load_manifest(self.directory)

    def test_missing_witness(self):
        # Existing evidence must cover the regenerated representative pairs.
        self.rewrite_json('equivalence_report.json', lambda d: d['rules'][0].update(witnesses=[]))
        with self.assertRaises(ManifestValidationError):
            load_manifest(self.directory)

    def test_rehashed_workload(self):
        # A changed workload summary cannot pass canonical validation.
        self.rewrite_json('workload_summary.json', lambda d: d.update(physical_episodes=1))
        with self.assertRaisesRegex(ManifestValidationError, 'workload_summary.json'):
            load_manifest(self.directory)


if __name__ == '__main__':
    unittest.main()
