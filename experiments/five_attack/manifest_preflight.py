#!/usr/bin/env python3
"""Compatibility shim: the evidence manifest is now interactionprism.verification.

Old file-path invocations (the superseded five_attack orchestrator) keep working.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from interactionprism import verification as _impl

if __name__ == '__main__':
    _impl.main_manifest()
