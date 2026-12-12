"""Audit a completed controlled run and verify its independently replayed pilot subset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pilot_audit import _audit_full, require


def audit_controlled(directory: Path, pilot_manifest_dir: Path, pilot_audit_report: Path) -> dict:
    """Audit the full controlled scope without executing any simulations."""
    return _audit_full(directory, purpose='full_controlled',
                       pilot_manifest_dir=pilot_manifest_dir,
                       pilot_audit_report=pilot_audit_report)


def main(argv: list[str] | None = None) -> int:
    """Publish a new audit report only after all checks pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pilot-manifest-dir', type=Path, required=True)
    parser.add_argument('--pilot-audit-report', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    require(not args.report.resolve().is_relative_to(args.output_dir.resolve()),
            'Write audit report outside execution directory')
    require(not args.report.resolve().is_relative_to(args.pilot_manifest_dir.resolve()),
            'Write audit report outside original pilot inputs')
    require(not args.report.exists(), 'Audit report already exists')
    report = audit_controlled(args.output_dir, args.pilot_manifest_dir, args.pilot_audit_report)
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(f"Controlled audit PASSED: {report['physical_episodes']} episodes, "
          f"{report['analysis_requests']} requests; "
          f"{report['pilot_overlap']['physical_episodes']} pilot episodes matched; "
          'zero simulations executed.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
