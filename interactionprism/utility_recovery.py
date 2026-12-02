"""Compatibility alias: implementation moved to interactionprism.training.clean_sft; old import paths keep working until the compat layer is retired (docs/REFACTOR_AUDIT_20261202.md)."""
import sys as _sys
from interactionprism.training import clean_sft as _impl
_sys.modules[__name__] = _impl
globals().update({k: v for k, v in vars(_impl).items() if not k.startswith('__')})
