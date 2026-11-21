"""Aggregate tied rankings by simulator state; preserve seed-level measurements and paired errors."""

import csv
import itertools
from collections import defaultdict, Counter
import numpy as np
from diagnostic_common import HERE, MODELS, RAW, read, write


def ranks(x):
    _, idx, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[idx]


def cor(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or x.std() < 1.0e-12 or y.std() < 1.0e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def rho(x, y):
    return cor(ranks(x), ranks(y))


def summarize_values(x):
    x = np.array([v for v in x if v is not None], float)
    if not len(x):
        return dict(n=0, mean=None, median=None, mean_ci95=None)
    rng = np.random.default_rng(27181)
    boot = rng.choice(x, (2000, len(x))).mean(1)
    return dict(
        n=len(x),
        mean=float(x.mean()),
        median=float(np.median(x)),
        mean_ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def tied_top(x):
    return np.flatnonzero(x == x.max())


def rank_summary(states, key, truth):
    p_all = []
    g_all = []
    p_ctr = []
    g_ctr = []
    rs = []
    hits = []
    regrets = []
    random_hit = []
    tie_pairs = flat = top_tied = qties = 0
    for rows in states:
        p = np.array([r[key] for r in rows])
        g = np.array([r[truth] for r in rows])
        p_all.extend(p)
        g_all.extend(g)
        p_ctr.extend(p - p.mean())
        g_ctr.extend(g - g.mean())
        rs.append(rho(p, g))
        tie_pairs += sum((g[i + 1 :] == g[i]).sum() for i in range(len(g)))
        if g.max() == g.min():
            flat += 1
            continue
        top = tied_top(g)
        choice = tied_top(p)
        top_tied += len(top) > 1
        qties += len(choice) > 1
        hits.append(np.isin(choice, top).mean())
        regrets.append(g.max() - g[choice].mean())
        random_hit.append(len(top) / len(g))
    return dict(
        pooled_pearson=cor(p_all, g_all),
        pooled_spearman=rho(p_all, g_all),
        within_state_pearson=cor(p_ctr, g_ctr),
        state_spearman=summarize_values(rs),
        top_hit=summarize_values(hits),
        chose_regret=summarize_values(regrets),
        chance_top_hit=np.mean(random_hit) if random_hit else None,
        all_return_ties=flat,
        return_tied_pairs=int(tie_pairs),
        pairs=sum(len(r) * (len(r) - 1) // 2 for r in states),
        states_tied_best_return=int(top_tied),
        states_tied_best_prediction=int(qties),
        bias=float(np.mean(np.array(p_all) - g_all)),
        mae=float(np.abs(np.array(p_all) - g_all).mean()),
    )


def simulation_rows(model, allow_partial):
    base = RAW / model
    anchors = {r["state_id"]: r for r in read(RAW / "shared-states.json")}
    results = defaultdict(list)
    raw_repeats = {}
    for path in sorted(base.glob("branches-*.json")):
        idx = path.stem.split("-")[-1]
        cont = base / f"continuation-{idx}.json"
        if not cont.exists():
            if allow_partial:
                continue
            raise FileNotFoundError(cont)
        blob = read(path)
        ctl = defaultdict(list)
        for r in read(cont):
            ctl[r["state_id"], r["name"], r["policy"]].append(r)
        visits = defaultdict(list)
        for r in blob["rollouts"]:
            visits[r["state_id"], r["name"], r["mode"]].append(r)
        count = len(blob["candidates"])
        assert len(blob["rollouts"]) == count * 5
        traj = np.load(base / f"counterfactual-{idx}.npz")
        names = (
            "mppi",
            "actor",
            "coast",
            "brake",
            "left",
            "right",
            "accelerate",
            "best_elite",
            "original_scalar",
        )
        for c in blob["candidates"]:
            s, name = c["state_id"], c["name"]
            closed = visits[s, name, "closed"]
            plan = visits[s, name, "planned"]
            assert len(closed) == 3 and len(plan) == 2
            c["q_all"] = np.mean(c["q_heads"])
            for j, q in enumerate(c["q_heads"]):
                c[f"head_{j}"] = q
            for key in ("G", "undiscounted", "goal", "collision", "offroad", "length", "distance_at_end"):
                c[key] = np.mean([r[key] for r in closed])
            c["danger"] = np.mean([r["offroad"] or r["collision"] for r in closed])
            c["G_99"] = np.mean(
                [
                    np.dot(
                        0.99 ** np.arange(r["length"]),
                        traj[f"{s}_{names.index(name)}_closed_{r['repeat']}"][:, 2],
                    )
                    for r in closed
                ]
            )
            for prefix, rows in (("prior", ctl[s, name, "prior"]), ("closed", ctl[s, name, "closed"])):
                assert len(rows) == 3
                for k in ("G", "target_return", "discounted_timeout_boot"):
                    c[prefix + "_" + k] = np.mean([r[k] for r in rows])
            for k in ("G", "true_h", "tail", "real_terminal_q", "real_h_alive"):
                c["measured_" + k] = np.mean([r[k] for r in plan])
            c["real_boot"] = 0.95**3 * c["measured_real_terminal_q"]
            c["H_error"] = c["plan_h"] - c["measured_true_h"]
            c["latent_boot_error"] = c["plan_boot"] - c["real_boot"]
            c["terminal_critic_error"] = c["real_boot"] - c["measured_tail"]
            c["time_and_term_diff"] = c["plan_alive"] - c["measured_real_h_alive"]
            c["total_error"] = c["plan_score"] - c["measured_G"]
            c["true_h_pred_boot"] = c["measured_true_h"] + c["plan_boot"]
            c["true_h_real_boot"] = c["measured_true_h"] + c["real_boot"]
            c["pred_h_true_tail"] = c["plan_h"] + c["measured_tail"]
            c["disc_goal_credit"] = (
                np.mean([0.95 ** (r["length"] - 1) for r in closed if r["goal"]])
                if any(r["goal"] for r in closed)
                else None
            )
            raw_repeats[s, name] = [r["G"] for r in closed]
            results[s].append(c)
        traj.close()
    assert allow_partial or len(results) == 112
    return results, raw_repeats, anchors


def assess(model, allow_partial=False):
    base = RAW / model
    table, reps, anchors = simulation_rows(model, allow_partial)
    if not table:
        return None
    states = list(table.values())
    flat = [r for rows in states for r in rows]
    errors = ("H_error", "latent_boot_error", "terminal_critic_error", "total_error")
    out = dict(
        states=len(states),
        candidates=len(flat),
        closed_rollouts=3 * len(flat),
        planned_rollouts=2 * len(flat),
        prior_controls=3 * len(flat),
        strata=dict(Counter(anchors[s]["stratum"] for s in table)),
    )
    ranks_out = {}
    for key, target in [
        ("q", "G"),
        ("q1", "G"),
        ("q2", "G"),
        ("q_all", "G"),
        ("q", "closed_target_return"),
        ("q", "prior_G"),
        ("q", "prior_target_return"),
        ("plan_score", "G"),
        ("plan_score", "measured_G"),
        ("true_h_pred_boot", "measured_G"),
        ("true_h_real_boot", "measured_G"),
        ("pred_h_true_tail", "measured_G"),
        ("plan_h", "measured_true_h"),
        ("plan_boot", "measured_tail"),
        ("real_boot", "measured_tail"),
    ]:
        ranks_out[f"{key}_vs_{target}"] = rank_summary(states, key, target)
    out["rank"] = ranks_out
    out["critic_by_stratum"] = {
        k: rank_summary([v for s, v in table.items() if anchors[s]["stratum"] == k], "q", "G")
        for k in out["strata"]
    }
    out["per_head"] = [rank_summary(states, "head_" + str(j), "G") for j in range(5)]
    x = lambda key: np.array([r[key] for r in flat], float)
    head_gap = abs(x("q1") - x("q2"))
    out["heads"] = dict(
        pair_corr=cor(x("q1"), x("q2")),
        pair_mae=np.mean(head_gap),
        pair_gap_q90=np.quantile(head_gap, 0.9),
        head_range=[float(x("q1").min()), float(x("q1").max()), float(x("q2").min()), float(x("q2").max())],
        head_bias=[float(np.mean(x("q1") - x("G"))), float(np.mean(x("q2") - x("G")))],
        median_q_in_state_span=np.median([np.ptp([r["q"] for r in rows]) for rows in states]),
        median_g_in_state_span=np.median([np.ptp([r["G"] for r in rows]) for rows in states]),
        head_agreement=0,
        flat_q=sum(np.ptp([r["q"] for r in rows]) < 1e-3 for rows in states),
    )
    class_counts = Counter()
    strows = []
    cmp = defaultdict(list)
    pairstats = defaultdict(lambda: [0, 0, 0])
    gammatest = Counter()
    consistent = Counter()
    reliable = []
    disagreement = 0
    meaningful = []
    per_selector = defaultdict(lambda: defaultdict(list))
    for s, rows in table.items():
        g = np.array([r["G"] for r in rows])
        pred = np.array([r["q"] for r in rows])
        pick = lambda name: next(r for r in rows if name in r["aliases"])
        m = pick("mppi")
        actor = pick("actor")
        elite = pick("best_elite")
        scalar = pick("original_scalar")
        best = rows[int(g.argmax())]
        qchoice = rows[int(pred.argmax())]
        iq1 = np.argmax([r["q1"] for r in rows])
        iq2 = np.argmax([r["q2"] for r in rows])
        disagreement += iq1 != iq2
        span = np.ptp(g)
        qgap = float(g.max() - qchoice["G"])
        mgap = float(g.max() - m["G"])
        if span > 0.05:
            meaningful.append(rows)
            class_counts["informative_span_gt_05"] += 1
            class_counts["q_poor" if qgap > 0.05 else "q_near_best"] += 1
            class_counts["mppi_poor" if mgap > 0.05 else "mppi_near_best"] += 1
            if mgap > 0.05:
                class_counts["q_poor_and_mppi_poor" if qgap > 0.05 else "q_near_and_mppi_poor"] += 1
                class_counts["mppi_poor_and_elite_best_improves_05"] += elite["G"] - m["G"] > 0.05
                class_counts["mppi_poor_and_better_in_sample_radius_01"] += any(
                    r["G"] - m["G"] > 0.05 and r["nearby_all"] > 0 for r in rows
                )
                class_counts["mppi_poor_and_better_in_final_elite_radius_01"] += any(
                    r["G"] - m["G"] > 0.05 and r["nearby_elite"] > 0 for r in rows
                )
                class_counts["mppi_poor_and_better_higher_fixed_score"] += any(
                    r["G"] - m["G"] > 0.05 and r["plan_score"] > m["plan_score"] for r in rows
                )
        keylist = list(itertools.combinations(range(len(rows)), 2))
        state_flips = 0
        state_pairs = 0
        for i, j in keylist:
            a, b = rows[i], rows[j]
            dif = np.subtract(reps[s, a["name"]], reps[s, b["name"]])
            if abs(dif.mean()) > 0.05 and (np.all(dif > 0) or np.all(dif < 0)):
                consistent["pairs"] += 1
                consistent["inversions"] += int((a["q"] - b["q"]) * dif.mean() < 0)
                consistent["ties"] += int(a["q"] == b["q"])
            for val in ("danger", "collision", "offroad", "goal"):
                high, low = (a, b) if a[val] > b[val] else (b, a)
                # A clear event frequency contrast across the three paired continuations.
                if high[val] < 2 / 3 or low[val] != 0:
                    continue
                prefer_high = val == "goal"
                if (high["G"] - low["G"]) * (1 if prefer_high else -1) <= 0.05:
                    continue
                counts = pairstats[val]
                counts[0] += 1
                counts[1] += (high["q"] - low["q"]) * (1 if prefer_high else -1) < 0
                counts[2] += high["q"] == low["q"]
            d95 = a["G"] - b["G"]
            d99 = a["G_99"] - b["G_99"]
            if abs(d95) > 1e-9 and abs(d99) > 1e-9:
                state_pairs += 1
                state_flips += d95 * d99 < 0
        gammatest.update(pairs=state_pairs, flips=state_flips, states_with_flip=int(state_flips > 0))
        for name in (
            "mppi",
            "actor",
            "coast",
            "brake",
            "left",
            "right",
            "accelerate",
            "best_elite",
            "original_scalar",
        ):
            r = pick(name)
            for field in (
                "G",
                "goal",
                "danger",
                "collision",
                "offroad",
                "plan_h",
                "plan_q",
                "plan_boot",
                "plan_score",
            ):
                per_selector[name][field].append(r[field])
            per_selector[name]["regret"].append(g.max() - r["G"])
        cmp["scalar_minus_batch"].append(scalar["G"] - m["G"])
        cmp["actor_minus_mppi"].append(actor["G"] - m["G"])
        cmp["top_elite_minus_mppi"].append(elite["G"] - m["G"])
        cmp["scalar_max_action_delta"].append(np.max(np.abs(np.subtract(scalar["action"], m["action"]))))
        cmp["q_span"].append(np.ptp(pred))
        cmp["planning_score_minus_selected"].append(m["best_sampled_score"] - m["plan_score"])
        cmp["plan_H_span"].append(np.ptp([r["plan_h"] for r in rows]))
        cmp["plan_boot_span"].append(np.ptp([r["plan_boot"] for r in rows]))
        for k in errors:
            values = np.array([r[k] for r in rows])
            cmp[k + "_within_state_mae"].append(np.mean(np.abs(values - values.mean())))
        repeat = np.array([reps[s, r["name"]] for r in rows])
        reliability = [rho(repeat[:, i], repeat[:, j]) for i, j in itertools.combinations(range(3), 2)]
        defined = [v for v in reliability if v is not None]
        cmp["repeat_rank_reliability"].append(np.mean(defined) if defined else None)
        if defined and np.mean(defined) >= 0.5:
            reliable.append(rows)
        cmp["mppi_nearest_oracle_sample"].append(min(rows[i]["min_action_distance"] for i in tied_top(g)))
        strows.append(
            dict(
                **anchors[s],
                candidates=len(g),
                spearman=rho(pred, g),
                true_span=span,
                q_regret=qgap,
                mppi_regret=mgap,
                actual_best=best["name"],
                q_best=qchoice["name"],
                actual_best_G=best["G"],
                mppi_G=m["G"],
                actor_G=actor["G"],
                actual_best_q=best["q"],
                mppi_q=m["q"],
                mppi_score=m["plan_score"],
                mppi_h=m["plan_h"],
                mppi_raw_terminal_q=m["plan_q"],
                best_score=best["plan_score"],
                mppi_elite_rank=m["elite_rank"],
            )
        )
    out["heads"]["head_agreement"] = 1 - disagreement / len(states)
    out["pairwise_danger_goal"] = {
        k: dict(pairs=v[0], incorrect=v[1], q_ties=v[2]) for k, v in pairstats.items()
    }
    out["gamma_95_to_99"] = dict(gammatest)
    out["consistent_paired_effects"] = dict(consistent)
    out["repeat_reliable_rank"] = rank_summary(reliable, "q", "G") if reliable else {}
    manual = []
    for rows in states:
        manual.append(
            [r for r in rows if set(r["aliases"]) & {"coast", "brake", "left", "right", "accelerate"}]
        )
    out["fixed_control_rank"] = rank_summary(manual, "q", "G")
    out["meaningful_rank"] = rank_summary(meaningful, "q", "G") if meaningful else {}
    out["classes"] = dict(class_counts)
    out["selection"] = {n: {k: np.mean(v) for k, v in fields.items()} for n, fields in per_selector.items()}
    out["paired"] = {k: summarize_values(v) for k, v in cmp.items()}
    out["scalar_first_action_over_01"] = sum(v > 0.1 for v in cmp["scalar_max_action_delta"])
    out["credit"] = {}
    for label, rows in (
        ("all", flat),
        ("selected", [r for r in flat if r["name"] == "mppi"]),
        ("live_at_h", [r for r in flat if r["measured_real_h_alive"] == 1]),
    ):
        out["credit"][label] = {
            k: dict(mae=np.mean([abs(r[k]) for r in rows]), bias=np.mean([r[k] for r in rows]))
            for k in errors
        }
    out["reconstruction_max"] = max(
        abs(r["total_error"] - r["H_error"] - r["latent_boot_error"] - r["terminal_critic_error"])
        for r in flat
    )
    out["score_rescore_max"] = max(r["reconstruction_error"] for r in flat if r["name"] == "mppi")
    out["score_rescore_median"] = np.median([r["reconstruction_error"] for r in flat if r["name"] == "mppi"])
    if not allow_partial:

        def csv_out(filename, records):
            fields = list(dict.fromkeys(k for row in records for k in row))
            with (base / filename).open("w") as f:
                writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)

        csv_out("state-rankings.csv", sorted(strows, key=lambda r: r["state_id"]))
        csv_out("candidate-results.csv", sorted(flat, key=lambda r: (r["state_id"], r["name"])))
    return out


def compare_scalar(model):
    path = RAW / model
    batch = read(path / "episodes.json")
    scalar = read(path / "scalar-episodes.json")
    assert set(batch) == set(scalar) and len(batch) == 256
    out = {}
    for key in ("success", "collision_rate", "offroad_rate", "total_reward", "route_completion"):
        x, y = np.array([[batch[m][key], scalar[m][key]] for m in batch]).T
        out[key] = dict(
            batch=x.mean(),
            scalar=y.mean(),
            scalar_minus_batch=summarize_values(y - x),
            wins=int((y > x).sum()),
            losses=int((y < x).sum()),
            ties=int((y == x).sum()),
        )
    return out


if __name__ == "__main__":
    overview = {}
    for model in MODELS:
        r = assess(model)
        r["scalar_full"] = compare_scalar(model)
        r["action_effects"] = read(RAW / model / "action-effects.json")
        r["paired_reproduction"] = read(RAW / model / "paired-reproduction.json")
        raw = read(RAW / model / "numerical-parity.json")
        r["precision_parity"] = {
            p: {
                k: dict(
                    mean=np.mean([a[k] for a in raw if a["precision"] == p]),
                    maximum=max(a[k] for a in raw if a["precision"] == p),
                )
                for k in raw[0]
                if k not in ("precision", "state_id")
            }
            for p in ("high", "highest")
        }
        w = read(RAW / model / "world-replay.json")
        episodes = read(RAW / model / "episodes.json").values()
        goals = [e for e in episodes if e["terminated"] and e["start_goal_distance"] >= 2]
        w["evaluation"].update(
            nontrivial_goal_median_steps=np.median([e["length"] for e in goals]),
            nontrivial_goal_mean_discount=np.mean([0.95 ** (e["length"] - 1) for e in goals]),
            nontrivial_goal_late_count=sum(e["length"] >= 60 for e in goals),
            nontrivial_goal_steps=[e["length"] for e in goals],
        )
        overview[model] = dict(**w, counterfactual=r)
    write(HERE / "summary.json", overview)
