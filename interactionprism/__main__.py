"""Unified entry point. Subcommand options are delegated to their native parsers.

Each command names the module that owns it and the function to call there, so a
stage can be reached by name without knowing which file it lives in.
"""
import argparse
import importlib
import sys

COMMANDS = {
    'run': ('run_pipeline', 'main', 'Unified pipeline controller (retrieval stage opt-in)'),
    'retrieve': ('candidates', 'main_retrieval', 'Candidate screening on the current model'),
    'detect': ('candidates', 'main_search', 'Variable-size coalition candidate discovery'),
    'calibrate': ('candidates', 'main_detection', 'Clean-calibrated stage-2 detection threshold'),
    'discover': ('verification', 'main_discover', 'Interaction-guided behavioural rule discovery'),
    'verify': ('verification', 'main_verify', 'Layered generation verification'),
    'verify-position': ('verification', 'main_position', 'Position-faithful verification'),
    'manifest': ('verification', 'main_manifest', 'Evidence manifest on current weights'),
    'purify': ('purification', 'main_purify', 'Interaction-nulling purification'),
    'nulling': ('purification', 'main_nulling', 'Standalone interaction-nulling retrain'),
    'counterfactual': ('purification', 'main_counterfactual', 'Counterfactual retrain baseline'),
    'clean-sft': ('purification', 'main_clean_sft', 'Stage-2 clean SFT driver'),
    'evaluate': ('purification', 'main_evaluate', 'Native Alpaca ASR evaluation'),
    'asr-stage': ('purification', 'main_asr_stage', 'Pipeline ASR stage runner'),
    'utility': ('purification', 'main_utility', 'lm-evaluation utility suite'),
    'audit': ('common', 'main_audit', 'Multi-arm behavioural protocol audit'),
    'structural': ('common', 'main_structural', 'Structural interaction profiling'),
    'sweep': ('research.signature_sweep', 'main', 'Minimal signature sweep'),
    'incremental': ('research.incremental', 'main', 'Incremental signature-cache pipeline'),
    'trigger-pool': ('research.trigger_pool', 'main', 'In-memory buffered trigger-pattern pool'),
    'clean-center': ('research.clean_center', 'main', 'Clean-only reference-centre analysis'),
    'quarantine': ('research.quarantine', 'main', 'Quarantine pools from confirmed signatures'),
    'evaluate-batch': ('research.batch_evaluation', 'main', 'Batch native Alpaca ASR evaluation'),
    'structural-control': ('research.structural_control', 'main', 'Structural control arm'),
    'structural-aggregate': ('research.structural_aggregate', 'main', 'Aggregate structural evidence'),
    'trigger-structure': ('trigger_structure', 'main', '4.2 trigger structure analysis (measure/exp1/exp2/exp3)'),
}

# Report-only tools never had an argument parser; handle --help before doing work.
REPORT_ONLY = ('sweep', 'quarantine', 'structural-control', 'structural-aggregate')


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog='python -m interactionprism',
        description='InteractionPrism research pipeline: candidate discovery, '
                    'verification and purification.')
    sub = parser.add_subparsers(dest='command', required=True)
    for command, (_, _, description) in COMMANDS.items():
        sub.add_parser(command, help=description, description=description, add_help=False)
    if not args or args[0] in ('-h', '--help'):
        parser.parse_args(args)
        return
    if args[0] not in COMMANDS:
        parser.error(f'unknown command: {args[0]}')
    name, rest = args[0], args[1:]
    module_name, func_name, description = COMMANDS[name]
    module = importlib.import_module('.' + module_name, __package__)
    if name in REPORT_ONLY:
        p = argparse.ArgumentParser(prog=f'python -m interactionprism {name}', description=description)
        p.parse_args(rest)
    old = sys.argv
    try:
        sys.argv = [f'python -m interactionprism {name}', *rest]
        return getattr(module, func_name)()
    finally:
        sys.argv = old


if __name__ == '__main__':
    main()
