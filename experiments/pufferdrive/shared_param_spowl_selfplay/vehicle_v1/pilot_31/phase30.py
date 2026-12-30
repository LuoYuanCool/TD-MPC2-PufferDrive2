"""Pilot31 fixed T1 boundary in committed optimizer steps."""
from clock30 import stage as planned
D_END=226224  # next fresh environment/16-update collection boundary
def stage(s):
    return 'T1' if D_END<s<=300000 else planned(s)
