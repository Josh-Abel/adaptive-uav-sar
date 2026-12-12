"""Validate, execute, inspect, resume or export Phase 6 validation, pilot or controlled runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiments.batch_runner import execution_status, resume_serial, run_serial
from .experiments.manifest_loader import load_manifest


def _positive_workers(value: str) -> int:
    """Parse a positive process count before loading the manifest."""
    try:
        workers = int(value)
        if workers < 1:
            raise ValueError
        return workers
    except ValueError as exc:
        raise argparse.ArgumentTypeError('workers must be a positive integer') from exc


def main(argv: list[str] | None = None) -> int:
    """Require explicit scope for fresh runs; resume uses only archived scope."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate')
    validate.add_argument('--manifest-dir', type=Path, required=True)
    run = commands.add_parser('run')
    run.add_argument('--manifest-dir', type=Path, required=True)
    run.add_argument('--output-dir', type=Path, required=True)
    scope = run.add_mutually_exclusive_group(required=True)
    scope.add_argument('--limit', type=int)
    scope.add_argument('--all', action='store_true', dest='all_episodes',
                       help='Explicitly execute every canonical episode in a pilot or controlled manifest.')
    scope.add_argument('--episode-id', action='append', dest='episode_ids')
    run.add_argument('--workers', type=_positive_workers, default=1)
    run.add_argument('--continue-on-error', action='store_true')
    resume = commands.add_parser('resume')
    resume.add_argument('--output-dir', type=Path, required=True)
    resume.add_argument('--workers', type=_positive_workers, default=1)
    resume.add_argument('--retry-errors', action='store_true')
    resume.add_argument('--continue-on-error', action='store_true')
    status = commands.add_parser('status')
    status.add_argument('--output-dir', type=Path, required=True)
    export = commands.add_parser('export')
    export.add_argument('--output-dir', type=Path, required=True)
    export.add_argument('--export-dir', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'export':
        from .experiments.batch_exports import export_batch
        print(json.dumps(export_batch(args.output_dir, export_dir=args.export_dir), indent=2, sort_keys=True))
        return 0
    if args.command == 'status':
        print(json.dumps(execution_status(args.output_dir), indent=2, sort_keys=True))
        return 0
    if args.command == 'validate':
        validated = load_manifest(args.manifest_dir)
        print(f'Experiment ID: {validated.matrix.experiment_id}')
        print(f'Analysis requests: {len(validated.matrix.requests)}')
        print(f'Unique physical episodes: {len(validated.plan.episodes)}')
        print('Manifest validation: passed; no search simulations executed.')
        return 0
    def progress(message: str) -> None:
        print(message, flush=True)
    if args.command == 'resume':
        state = resume_serial(args.output_dir, retry_errors=args.retry_errors,
                              continue_on_error=args.continue_on_error, progress=progress, workers=args.workers)
    else:
        validated = load_manifest(args.manifest_dir)
        state = run_serial(validated, args.output_dir, limit=args.limit,
                           episode_ids=None if args.episode_ids is None else tuple(args.episode_ids),
                           all_episodes=args.all_episodes, continue_on_error=args.continue_on_error,
                           progress=progress, workers=args.workers)
    label = {'full_pilot': 'Full pilot', 'full_controlled': 'Full controlled',
             'validation_only': 'Validation batch'}[state.get('purpose', 'validation_only')]
    print(f"{label}: {state['completed']}/{state['selected']} completed; {state['error']} errors")
    print(f'Output directory: {args.output_dir}')
    return 0 if state['completed'] == state['selected'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
