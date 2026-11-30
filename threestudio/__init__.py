"""Minimal ``threestudio`` compatibility shim for REALM-Code.

``reason_seg.py`` imports a handful of symbols from ``threestudio`` but never
uses any of them in the executed code paths (verified: every imported symbol
occurs exactly once in the file, on its own import statement).  ``threestudio``
itself is a large research codebase that is not required by REALM.

Rather than editing the upstream sources, this package provides the referenced
module paths with lightweight stand-ins so that ``import reason_seg`` succeeds
and the REALM agent pipeline can run.

If the real ``threestudio`` project is installed, it will take precedence when
it is earlier on ``sys.path``.
"""

__version__ = "0.0.0-realm-shim"
