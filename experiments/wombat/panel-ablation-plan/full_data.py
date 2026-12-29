"""Definitions shared with the original 25-study generator."""
from common import WORK
D=WORK/'full'
RULES=('random','pre_mean','pre_slope','recent_shock','preperiod_PC1_proxy')
SC=[(rule,b,cal) for rule in RULES for b in ((0.,) if rule=='random' else (.5,1.5)) for cal in ('common','staggered')]
