"""Paired grid diagnostics with rule-level uncertainty for frozen checkpoints."""

from collections import defaultdict
from typing import NamedTuple

import numpy as np
import torch


class QueryScore(NamedTuple):
    rule: str
    errors: int
    copy_errors: int
    false_edits: int
    area: int
    cross_scale: bool
    missed: int


class PairedGridScores:
    """Keep query counts and cluster all queries of each rule for inference."""

    def __init__(self):
        self.rows = defaultdict(list)
        self.details = defaultdict(lambda: defaultdict(list))

    def add(self, condition, rules, inputs, targets, predictions, cross_scale):
        """Transfer integer counts once per batch, preserving episode order."""
        changed = targets != inputs
        wrong = targets != predictions
        counts = (
            torch.stack(
                (
                    wrong.sum((-1, -2)),
                    changed.sum((-1, -2)),
                    ((predictions != inputs) & ~changed).sum((-1, -2)),
                    ((predictions == inputs) & changed).sum((-1, -2)),
                ),
                dim=-1,
            )
            .cpu()
            .tolist()
        )
        area = inputs.shape[-1] * inputs.shape[-2]
        for rule, queries in zip(rules, counts):
            base = rule.split("@")[0]
            for errors, copy_errors, false_edits, missed in queries:
                self.rows[condition].append(
                    QueryScore(
                        base,
                        errors,
                        copy_errors,
                        false_edits,
                        area,
                        cross_scale,
                        missed,
                    )
                )

            if condition == "adapted":
                errors, changes, false_edits, missed = map(sum, zip(*queries))
                sites = area * len(queries)
                hits = changes - missed
                for name, numerator, denominator in (
                    ("cell_accuracy", sites - errors, sites),
                    ("changed_accuracy", changes - errors + false_edits, changes),
                    (
                        "unchanged_accuracy",
                        sites - changes - false_edits,
                        sites - changes,
                    ),
                    ("edit_precision", hits, hits + false_edits),
                    ("edit_recall", hits, changes),
                ):
                    if denominator:
                        self.details[name][base].append(numerator / denominator)
                    else:
                        self.details[name].setdefault(base, [])

    def summarize(self, seed, families=None):
        """Compute paired gains and percentile intervals over independent rules."""
        out = {}
        for name, groups in self.details.items():
            means = [np.mean(group) for group in groups.values() if group]
            out["adapted_" + name] = float(np.mean(means)) if means else 0.0
        by_rule = defaultdict(dict)
        for condition, rows in self.rows.items():
            groups = defaultdict(list)
            ratios = []
            for rule, errors, copied, _, area, _, _ in rows:
                gain = (copied - errors) / area
                groups[rule].append((errors == 0, gain))
                if copied:
                    ratios.append(errors / copied)
            for rule, scores in groups.items():
                by_rule[condition][rule] = np.mean(scores, axis=0)
            prefix = condition + "_"
            out[prefix + "copy_gain_area"] = float(
                np.mean([value[1] for value in by_rule[condition].values()])
            )
            if ratios:
                out[prefix + "median_error_ratio"] = float(np.median(ratios))
                out[prefix + "fraction_beating_copy"] = float(
                    np.mean(np.asarray(ratios) < 1)
                )
            out[prefix + "ratio_queries"] = len(ratios)
            out[prefix + "missed_edits_per_query"] = float(
                np.mean([r.missed for r in rows])
            )
            out[prefix + "wrong_color_per_query"] = float(
                np.mean([r.errors - r.false_edits - r.missed for r in rows])
            )
            out[prefix + "mean_errors"] = float(np.mean([r.errors for r in rows]))
            out[prefix + "within_five"] = float(np.mean([r.errors <= 5 for r in rows]))
            if condition == "adapted":
                out["copy_mean_errors"] = float(np.mean([r.copy_errors for r in rows]))
                out["copy_exact_grid"] = float(
                    np.mean([r.copy_errors == 0 for r in rows])
                )
            out[prefix + "false_edits_per_query"] = float(
                np.mean([r.false_edits for r in rows])
            )
            out[prefix + "exact_grid"] = float(
                np.mean([value[0] for value in by_rule[condition].values()])
            )
            for cross, name in ((True, "cross_scale"), (False, "same_scale")):
                subset = [r for r in rows if r.cross_scale == cross]
                if subset:
                    out[prefix + name + "_queries"] = len(subset)
                    out[prefix + name + "_exact"] = float(
                        np.mean([r.errors == 0 for r in subset])
                    )

        rules = sorted(by_rule["adapted"])
        if not rules:
            return out
        if families:
            subsets = defaultdict(list)
            for rule, errors, copied, _, area, _, _ in self.rows["adapted"]:
                family = families[rule]
                subsets[family].append((errors, copied, area))
                if area == 400:
                    subsets[family + "_20x20"].append((errors, copied, area))
            for name, subset in subsets.items():
                errors, copied, area = np.asarray(subset).T
                key = "family_" + name
                out[key + "_queries"] = len(subset)
                out[key + "_exact"] = float(np.mean(errors == 0))
                out[key + "_copy_gain_area"] = float(np.mean((copied - errors) / area))

        rng = np.random.default_rng(seed)
        draws = rng.integers(len(rules), size=(2000, len(rules)))
        adapted = np.stack([by_rule["adapted"][r] for r in rules])
        gains = {"copy_gain_area": adapted[:, 1]}
        for control in ("empty", "wrong_rule", "one_shot", "three_shot", "direct"):
            if control in by_rule:
                other = np.stack([by_rule[control][r] for r in rules])
                gains["gain_vs_" + control] = adapted[:, 0] - other[:, 0]
                gains["area_gain_vs_" + control] = adapted[:, 1] - other[:, 1]
        for name, gain in gains.items():
            low, high = np.quantile(gain[draws].mean(axis=1), [0.025, 0.975])
            out[name] = float(gain.mean())
            out[name + "_ci_low"] = float(low)
            out[name + "_ci_high"] = float(high)
        return out
