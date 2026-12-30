"""Pilot30 离线时钟、预算与提交覆盖检查。只用标准库，不加载任何模型或数据源。
python -B clock30.py --plan clock30_plan.csv
python -B clock30.py --check committed.csv --budget packets.csv [--final]
"""
import argparse
import csv
import math
from pathlib import Path

TOTAL = 350000
# 首选槽位，可在保持总预算和保护条件下回流。每个数是实际 rollout 条数。
BUDGET = dict(center=96, paired=96, discovery=168, restore=120,
              direction=48, verify=48, sentinel=24)


def require(ok, context):
    if not ok:
        raise ValueError(context)


def stage(s):
    return next(v for n, v in [(100000, "common"), (300000, "D"),
                (310000, "T1"), (330000, "R0"), (TOTAL, "R0-LR")] if s <= n)


def due(s):
    require(1 <= s <= TOTAL, s)
    r = (s - 1) % 8 == 0
    return ((s - 1) // 1000 * 1000, int(r), int((s - 1) % 16 == 0),
            int(r or s % 1000 == 0))


