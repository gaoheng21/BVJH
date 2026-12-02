"""Compatibility alias: implementation moved to interactionprism.core.retrieval; old import paths and `python -m interactionprism.e8_current_retrieval` keep working until the compat layer is retired (docs/REFACTOR_AUDIT_20261202.md)."""
import sys as _sys
from interactionprism.core import retrieval as _impl
_sys.modules[__name__] = _impl
globals().update({k: v for k, v in vars(_impl).items() if not k.startswith('__')})
if __name__ == '__main__':
    run(parser().parse_args())
