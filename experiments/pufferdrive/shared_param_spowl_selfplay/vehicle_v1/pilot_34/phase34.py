from clock34 import D_END,TOTAL
def planned(s):
    return next(v for n, v in [(100000, "common"), (300000, "D"),
                (310000, "T1"), (330000, "R0"), (TOTAL, "R0-LR")] if s <= n)


def stage(s):
    return 'T1' if D_END<s<=300000 else planned(s)
