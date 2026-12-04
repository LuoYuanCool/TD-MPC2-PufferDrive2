"""Index pre-event observations by time-to-first-contact, within a single target life."""
import numpy as np
from world_replay import danger_masks


def windows(event, goal):
    # Same onset and one-to-three action lookahead as the existing white-box probe.
    # Exclude pre-states already in an accident and intervening incidents of either kind.
    event = np.asarray(event)
    n = len(event)
    incident = event != 0
    previous_safe = np.r_[True, ~incident[:-1]]
    old_masks = danger_masks(event)
    danger, full = {}, {}
    for label, code, old in zip(("collision","offroad"), (1,2), old_masks):
        lead = np.zeros(n, dtype=np.int8)
        for stop in np.flatnonzero((event == code) & previous_safe):
            for gap in (1,2,3):
                start = stop + 1 - gap
                if start < 0 or not previous_safe[start] or incident[start:stop].any():
                    continue
                lead[start] = gap
        assert np.all(old[lead>0])
        danger[label] = lead
        full[label] = np.flatnonzero(lead==3)
    full["normal"] = np.array([t for t in range(n-2) if previous_safe[t] and not
        (incident[t:t+3].any() or goal[t:t+3].any())],dtype=int)
    return danger, full
