"""Pilot30 run amendment requested immediately after step 226217. Only advance D -> T1."""
from clock30 import stage as planned
D_END=226224  # next fresh environment/16-update collection boundary
def stage(s):
    return 'T1' if D_END<s<=300000 else planned(s)
