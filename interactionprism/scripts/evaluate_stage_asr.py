#!/usr/bin/env python3
"""Compatibility shim: moved to interactionprism/stages/stage07_asr_evaluation.py.

Old file-path invocations keep working; retirement is tracked in
docs/REFACTOR_AUDIT_20261202.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from interactionprism.stages import stage07_asr_evaluation as _impl

if __name__ == '__main__':
    _impl.main()
