"""The multi-seed study: is the single-scene finding a property of one draw?

`semmap check` re-derives the headline on one scene (seed 0). One scene is one
sample: a different object layout, a different set of corrupted (class, sector)
pairs and a different noise stream could move every number. This module runs
the same comparison over many seeds and reports the spread, the paired
differences, and how many seeds each claim holds on.

Every configuration within a seed shares the scene, the trajectory and the rays,
so the per-seed differences are paired and the spread of the *difference* is
the honest measure of how stable the effect is.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from statistics import mean, stdev

import numpy as np

from .evaluate import RunConfig, run
from .gate import Check
from .scene import CLASS_NAMES
from .sensor import N_SECTORS

#: `tag -> (detector, fusion)`. The mixed rows are the correlation dial at a
#: fixed 85% per-frame accuracy: rho is the fraction of errors that are
#: sector-correlated. rho = 0 is `independent:0.85`, rho = 1 is `viewbias:0.85`.
STUDY: dict[str, tuple[str, str]] = {
    "independent70": ("independent:0.7", "bayes"),
    "independent85": ("independent:0.85", "bayes"),
    "mixed85_rho25": ("mixed:0.85:0.25", "bayes"),
    "mixed85_rho50": ("mixed:0.85:0.5", "bayes"),
    "mixed85_rho75": ("mixed:0.85:0.75", "bayes"),
    "viewbias85": ("viewbias:0.85", "bayes"),
    "independent85_sector": ("independent:0.85", "bayes_sector"),
    "viewbias85_sector": ("viewbias:0.85", "bayes_sector"),
}

#: The dial, in order, with its rho value.
DIAL: tuple[tuple[str, float], ...] = (
    ("independent85", 0.0),
    ("mixed85_rho25", 0.25),
    ("mixed85_rho50", 0.5),
    ("mixed85_rho75", 0.75),
    ("viewbias85", 1.0),
)

METRICS = ("frame_accuracy", "semantic_miou", "semantic_miou_observed", "ece", "mean_confidence")
SMALL_OBJECTS = ("table", "chair", "box")


def geometry_stats(config: RunConfig) -> dict:
    """How many times, and from how many sectors, each observed voxel is seen.

    This is the quantity the mechanism depends on: correlated error can only
    accumulate if a voxel's observations come from few distinct sectors.
    """
    from .evaluate import geometry_for

    _, frames = geometry_for(config)
    voxels = np.concatenate([f.hit_voxels for f in frames])
    sectors = np.concatenate([f.hit_octants for f in frames]).astype(np.int64)
    labels = np.concatenate([f.hit_labels for f in frames]).astype(np.int64)
    _, first_hit, per_voxel = np.unique(voxels, return_index=True, return_counts=True)
    pairs = np.unique(voxels * N_SECTORS + sectors)
    _, sectors_per_voxel = np.unique(pairs // N_SECTORS, return_counts=True)
    # A voxel's true class does not depend on which ray hit it, so the first hit's
    # label is the voxel's label. Both arrays are sorted by voxel index.
    voxel_class = labels[first_hit]
    stats = {
        "observed_voxels": int(per_voxel.size),
        "observations_per_voxel_mean": round(float(per_voxel.mean()), 6),
        "observations_per_voxel_median": float(np.median(per_voxel)),
        "sectors_per_voxel_mean": round(float(sectors_per_voxel.mean()), 6),
        "sectors_per_voxel_median": float(np.median(sectors_per_voxel)),
        "share_seen_from_one_sector": round(float((sectors_per_voxel == 1).mean()), 6),
    }
    # Per class, so that claims about which classes are seen from fewer
    # directions can be checked rather than asserted.
    for index, name in enumerate(CLASS_NAMES, start=1):
        mask = voxel_class == index
        if mask.any():
            stats[f"sectors_per_voxel_mean_{name}"] = round(
                float(sectors_per_voxel[mask].mean()), 6
            )
            stats[f"share_seen_from_one_sector_{name}"] = round(
                float((sectors_per_voxel[mask] == 1).mean()), 6
            )
    return stats


def run_study(base: RunConfig, seeds: list[int]) -> dict:
    """Run every STUDY configuration on every seed. Returns plain JSON-able data."""
    per_seed: dict[str, dict[str, dict]] = {}
    geometry: dict[str, dict] = {}
    for seed in seeds:
        row: dict[str, dict] = {}
        for tag, (detector, fusion) in STUDY.items():
            config = base.model_copy(update={"detector": detector, "fusion": fusion, "seed": seed})
            m = run(config, tag=tag).metrics
            row[tag] = {
                **{k: round(getattr(m, k), 6) for k in METRICS},
                "n_observations": m.n_observations,
                "per_class_iou": {
                    k: (None if v is None else round(v, 6)) for k, v in m.per_class_iou.items()
                },
            }
        per_seed[str(seed)] = row
        geometry[str(seed)] = geometry_stats(base.model_copy(update={"seed": seed}))
    return {
        "scene": base.model_dump(mode="json", exclude={"detector", "fusion", "seed"}),
        "seeds": seeds,
        "configs": {tag: {"detector": d, "fusion": f} for tag, (d, f) in STUDY.items()},
        "geometry": geometry,
        "per_seed": per_seed,
    }


@dataclass(frozen=True)
class Summary:
    mean: float
    sd: float
    lo: float
    hi: float

    def fmt(self, digits: int = 3) -> str:
        return f"{self.mean:.{digits}f} ± {self.sd:.{digits}f}"


def summarise(values: list[float]) -> Summary:
    sd = stdev(values) if len(values) > 1 else 0.0
    return Summary(mean(values), sd, min(values), max(values))


def _series(data: dict, tag: str, key: str) -> list[float]:
    return [data["per_seed"][s][tag][key] for s in map(str, data["seeds"])]


def _paired(data: dict, a: str, b: str, key: str) -> list[float]:
    """Per-seed `a - b`."""
    return [x - y for x, y in zip(_series(data, a, key), _series(data, b, key), strict=True)]


def _class_iou(data: dict, tag: str, cls: str) -> list[float]:
    out = []
    for s in map(str, data["seeds"]):
        v = data["per_seed"][s][tag]["per_class_iou"].get(cls)
        if v is not None:
            out.append(v)
    return out


def _geometry_rows(data: dict) -> list[str]:
    rows = []
    labels = {
        "observed_voxels": "observed voxels",
        "observations_per_voxel_mean": "observations per voxel (mean)",
        "observations_per_voxel_median": "observations per voxel (median)",
        "sectors_per_voxel_mean": "distinct sectors per voxel (mean, of 16)",
        "sectors_per_voxel_median": "distinct sectors per voxel (median)",
        "share_seen_from_one_sector": "share of voxels seen from a single sector",
    }
    for key, label in labels.items():
        vals = [data["geometry"][s][key] for s in map(str, data["seeds"])]
        fmt = "{:.0f}" if key == "observed_voxels" else "{:.2f}"
        rows.append(
            f"| {label} | {fmt.format(mean(vals))} | "
            f"{fmt.format(min(vals))} to {fmt.format(max(vals))} |"
        )
    return rows


def _geometry_class_rows(data: dict) -> list[str]:
    rows = []
    for name in CLASS_NAMES:
        geo = [data["geometry"][s] for s in map(str, data["seeds"])]
        if not all(f"sectors_per_voxel_mean_{name}" in g for g in geo):
            continue
        sectors = mean(g[f"sectors_per_voxel_mean_{name}"] for g in geo)
        single = mean(g[f"share_seen_from_one_sector_{name}"] for g in geo)
        rows.append(f"| {name} | {sectors:.2f} | {single:.2f} |")
    return rows


def render(data: dict) -> str:
    """The study as markdown. Every number is computed from `data`."""
    n = len(data["seeds"])
    seeds = data["seeds"]
    lines = [
        "# Multi-seed study",
        "",
        f"Generated by `semmap study` over {n} seeds ({seeds[0]}..{seeds[-1]}). Each seed is a",
        "different object layout, a different set of corrupted (class, sector) pairs and a",
        "different noise stream; within a seed every row shares the same rays. Values are",
        f"mean ± sample standard deviation over the {n} seeds.",
        "",
        "## How each voxel is seen",
        "",
        "Detector-independent, from the rays alone.",
        "",
        "| quantity | mean over seeds | range |",
        "| --- | ---: | ---: |",
        *_geometry_rows(data),
        "",
        "By true class of the voxel (mean over seeds of the per-seed value):",
        "",
        "| class | distinct sectors per voxel (mean) | share seen from a single sector |",
        "| --- | ---: | ---: |",
        *_geometry_class_rows(data),
        "",
        "## All configurations",
        "",
        "| tag | detector | fusion | frame acc | mIoU | mIoU (obs) | ECE | mean conf |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag, cfg in data["configs"].items():
        cells = [
            summarise(_series(data, tag, "frame_accuracy")).fmt(4),
            summarise(_series(data, tag, "semantic_miou")).fmt(),
            summarise(_series(data, tag, "semantic_miou_observed")).fmt(),
            summarise(_series(data, tag, "ece")).fmt(),
            summarise(_series(data, tag, "mean_confidence")).fmt(),
        ]
        lines.append(
            f"| `{tag}` | `{cfg['detector']}` | {cfg['fusion']} | " + " | ".join(cells) + " |"
        )

    lines += [
        "",
        "## Paired differences",
        "",
        "Per-seed difference, then summarised. `holds` counts the seeds on which the",
        "difference has the stated sign.",
        "",
        "| comparison | metric | mean | sd | min | max | holds |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, a, b, key, sign in PAIRS:
        d = _paired(data, a, b, key)
        s = summarise(d)
        holds = sum(1 for x in d if (x > 0 if sign > 0 else x < 0))
        lines.append(
            f"| {label} | {key} | {s.mean:+.3f} | {s.sd:.3f} | {s.lo:+.3f} | {s.hi:+.3f} | "
            f"{holds}/{n} |"
        )

    lines += [
        "",
        "## The correlation dial (85% frame accuracy throughout)",
        "",
        "| rho | frame acc | mIoU | ECE |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for tag, rho in DIAL:
        lines.append(
            f"| {rho:.2f} | {summarise(_series(data, tag, 'frame_accuracy')).fmt(4)} | "
            f"{summarise(_series(data, tag, 'semantic_miou')).fmt()} | "
            f"{summarise(_series(data, tag, 'ece')).fmt()} |"
        )

    lines += [
        "",
        "## Per-class IoU, `independent85` minus `viewbias85`",
        "",
        "Positive means correlated error cost that class IoU. Seeds where a class is",
        "absent from both truth and prediction are skipped.",
        "",
        "| class | mean | sd | seeds where correlated error is worse |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cls in CLASS_NAMES:
        a, b = _class_iou(data, "independent85", cls), _class_iou(data, "viewbias85", cls)
        if len(a) != len(b) or not a:
            continue
        d = [x - y for x, y in zip(a, b, strict=True)]
        s = summarise(d)
        worse = sum(1 for x in d if x > 0)
        lines.append(f"| {cls} | {s.mean:+.3f} | {s.sd:.3f} | {worse}/{len(d)} |")
    return "\n".join(lines) + "\n"


#: (label, a, b, metric, expected sign of a - b)
PAIRS: tuple[tuple[str, str, str, str, int], ...] = (
    (
        "independent85 - viewbias85 (matched accuracy)",
        "independent85",
        "viewbias85",
        "semantic_miou",
        +1,
    ),
    ("viewbias85 - independent85 (matched accuracy)", "viewbias85", "independent85", "ece", +1),
    (
        "independent70 - viewbias85 (15 points less accurate)",
        "independent70",
        "viewbias85",
        "semantic_miou",
        +1,
    ),
    (
        "viewbias85_sector - viewbias85 (mitigation, correlated)",
        "viewbias85_sector",
        "viewbias85",
        "semantic_miou",
        +1,
    ),
    (
        "independent85_sector - independent85 (mitigation cost, independent)",
        "independent85_sector",
        "independent85",
        "semantic_miou",
        -1,
    ),
)


def study_checks(data: dict) -> list[Check]:
    """Regression gates on the multi-seed result.

    The thresholds were set after the first run of the study, so these are not
    hypothesis tests. They exist so that a code change which weakens the
    multi-seed result fails CI instead of silently changing the README.
    """
    n = len(data["seeds"])
    checks: list[Check] = []

    d = _paired(data, "independent85", "viewbias85", "semantic_miou")
    holds = sum(x > 0 for x in d)
    checks.append(
        Check(
            "matched-accuracy gap holds on every seed",
            holds == n and mean(d) >= 0.05,
            f"independent85 beats viewbias85 on {holds}/{n} seeds, mean {mean(d):+.3f} mIoU "
            f"(need {n}/{n} and >= +0.050)",
        )
    )

    e = _paired(data, "viewbias85", "independent85", "ece")
    holds = sum(x > 0 for x in e)
    checks.append(
        Check(
            "correlated error is worse calibrated on every seed",
            holds == n,
            f"viewbias85 has higher ECE on {holds}/{n} seeds, mean {mean(e):+.3f} (need {n}/{n})",
        )
    )

    dial = [mean(_series(data, tag, "semantic_miou")) for tag, _ in DIAL]
    monotone = all(x > y for x, y in zip(dial, dial[1:], strict=False))
    checks.append(
        Check(
            "map quality falls monotonically along the correlation dial",
            monotone,
            "mean mIoU at rho = 0, .25, .5, .75, 1: " + ", ".join(f"{x:.3f}" for x in dial),
        )
    )

    accs = [x for tag, _ in DIAL for x in _series(data, tag, "frame_accuracy")]
    spread = max(accs) - min(accs)
    checks.append(
        Check(
            "the dial holds frame accuracy fixed",
            spread <= 0.01 and all(abs(a - 0.85) <= 0.005 for a in accs),
            f"frame accuracy along the dial spans {min(accs):.4f}..{max(accs):.4f} "
            f"(need every run within 0.005 of 0.85)",
        )
    )
    return checks


def compare_to_committed(fresh: dict, committed: dict, tol: float = 1e-6) -> list[str]:
    """Differences between a fresh study and the committed one, beyond `tol`."""
    problems: list[str] = []
    if fresh["seeds"] != committed["seeds"] or fresh["configs"] != committed["configs"]:
        return ["seeds or configurations differ from the committed study"]
    if fresh["scene"] != committed["scene"]:
        return ["scene configuration differs from the committed study"]
    for s, geo in committed["geometry"].items():
        for key, value in geo.items():
            if not math.isclose(fresh["geometry"][s][key], value, abs_tol=tol):
                problems.append(f"seed {s} geometry {key}: {fresh['geometry'][s][key]} vs {value}")
    for s, row in committed["per_seed"].items():
        for tag, metrics in row.items():
            got = fresh["per_seed"][s][tag]
            for key in METRICS:
                if not math.isclose(got[key], metrics[key], abs_tol=tol):
                    problems.append(f"seed {s} {tag} {key}: {got[key]} vs committed {metrics[key]}")
            for cls, value in metrics.get("per_class_iou", {}).items():
                fresh_value = got["per_class_iou"].get(cls)
                if (value is None) != (fresh_value is None) or (
                    value is not None and not math.isclose(fresh_value, value, abs_tol=tol)
                ):
                    problems.append(
                        f"seed {s} {tag} per-class IoU {cls}: {fresh_value} vs committed {value}"
                    )
    return problems


def dump(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=False) + "\n"
