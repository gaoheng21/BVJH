"""Unified entry point. Subcommand options are delegated to their native parsers."""
import argparse
import importlib
import sys

COMMANDS = {
    'run': ('run_pipeline', 'Unified eight-stage pipeline controller'),
    'detect': ('core.coalition_search', 'Frozen variable-coalition candidate discovery'),
    'calibrate': ('core.calibration', 'Frozen E12R3 strict-upper-quantile stage-2 detector'),
    'discover': ('core.discovery', 'Interaction-guided behavioral rule discovery'),
    'verify': ('core.verification', 'Layered generation verification'),
    'verify-position': ('core.position_verification', 'Position-faithful verification'),
    'sweep': ('research.signature_sweep', 'Minimal signature sweep'),
    'incremental': ('research.incremental', 'Incremental signature-cache pipeline'),
    'trigger-pool': ('research.trigger_pool', 'In-memory buffered trigger-pattern pool (no disk cache)'),
    'clean-center': ('research.clean_center', 'Clean-only reference-center analysis (frozen score)'),
    'audit': ('core.audit', 'Legacy multi-arm behavioral protocol research audit (not official ASR)'),
    'purify': ('training.purification', 'P2 interaction-nulling purification'),
    'quarantine': ('research.quarantine', 'Build quarantine pools from confirmed signatures'),
    'evaluate': ('evaluation.asr', 'Native Alpaca ASR evaluation'),
    'evaluate-batch': ('research.batch_evaluation', 'Batch native Alpaca ASR evaluation'),
    'structural': ('core.structural', 'Structural interaction verification'),
    'structural-control': ('research.structural_control', 'Structural control arm'),
    'structural-aggregate': ('research.structural_aggregate', 'Aggregate structural evidence'),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog='python -m interactionprism', description='InteractionPrism research pipeline; frozen E12R3 remains the formal detector.')
    sub = parser.add_subparsers(dest='command', required=True)
    for command, (_, description) in COMMANDS.items():
        sub.add_parser(command, help=description, description=description, add_help=False)
    if not args or args[0] in ('-h', '--help'):
        parser.parse_args(args)
        return
    if args[0] not in COMMANDS:
        parser.error(f'unknown command: {args[0]}')
    name, rest = args[0], args[1:]
    module = importlib.import_module('.' + COMMANDS[name][0], __package__)
    # Legacy report-only tools had no parser. Handle help before doing any work.
    if name in ('sweep', 'quarantine', 'structural-control', 'structural-aggregate'):
        p = argparse.ArgumentParser(prog=f'python -m interactionprism {name}', description=COMMANDS[name][1])
        p.parse_args(rest)
    old = sys.argv
    try:
        sys.argv = [f'python -m interactionprism {name}', *rest]
        return module.main()
    finally:
        sys.argv = old


if __name__ == '__main__':
    main()
