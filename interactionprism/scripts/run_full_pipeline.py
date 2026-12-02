#!/usr/bin/env python3
"""Compatibility shim: the controller moved to interactionprism/run_pipeline.py.

Old file-path invocations (README, PROJECT_HANDOFF) keep working; retirement is
tracked in docs/REFACTOR_AUDIT_20261202.md.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from interactionprism.run_pipeline import main

if __name__ == '__main__':
    main()
