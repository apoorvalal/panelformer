"""Synthetic-only imports for design.py. No private study rosters are bundled."""
ALLOWED = VALID = frozenset()

def __getattr__(name):
    if name == "SEALED":
        raise ImportError("Use the authorized panel-pilot workspace for the study exclusion roster.")
    raise AttributeError(name)
