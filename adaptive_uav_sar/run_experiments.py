"""Validate a Phase 6 manifest or run a fresh serial validation subset."""
from __future__ import annotations

import argparse
from pathlib import Path

from .experiments.batch_runner import run_serial
from .experiments.manifest_loader import load_manifest


def main(argv: list[str] | None = None) -> int:
    """Require explicit execution scope; full pilot and resume are not enabled."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate')
    validate.add_argument('--manifest-dir', type=Path, required=True)
    run = commands.add_parser('run')
    run.add_argument('--manifest-dir', type=Path, required=True)
    run.add_argument('--output-dir', type=Path, required=True)
    scope = run.add_mutually_exclusive_group(required=True)
    scope.add_argument('--limit', type=int)
    scope.add_argument('--episode-id', action='append', dest='episode_ids')
    run.add_argument('--workers', type=int, choices=(1,), default=1)
    run.add_argument('--continue-on-error', action='store_true')
    args = parser.parse_args(argv)
    validated = load_manifest(args.manifest_dir)
    if args.command == 'validate':
        print(f'Experiment ID: {validated.matrix.experiment_id}')
        print(f'Analysis requests: {len(validated.matrix.requests)}')
        print(f'Unique physical episodes: {len(validated.plan.episodes)}')
        print('Manifest validation: passed; no search simulations executed.')
        return 0
    state = run_serial(validated, args.output_dir, limit=args.limit,
                       episode_ids=None if args.episode_ids is None else tuple(args.episode_ids),
                       continue_on_error=args.continue_on_error,
                       progress=lambda message: print(message, flush=True))
    print(f"Validation batch: {state['completed']}/{state['selected']} completed; {state['error']} errors")
    print(f'Output directory: {args.output_dir}')
    return 1 if state['error'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
