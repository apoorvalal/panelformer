"""Synthetic-only import surface. No empirical pilot draws are part of Wombat."""
STRATA = {}

def bank():
    raise RuntimeError("The empirical training bank requires the original panel-pilot workspace.")
