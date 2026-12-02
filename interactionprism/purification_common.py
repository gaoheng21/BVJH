"""Compatibility alias: implementation moved to interactionprism.common.purification_common; old import paths keep working until the compat layer is retired (docs/REFACTOR_AUDIT_20261202.md)."""
import sys as _sys
from interactionprism.common import purification_common as _impl
_sys.modules[__name__] = _impl
globals().update({k: v for k, v in vars(_impl).items() if not k.startswith('__')})
