"""Semantic detectors: models of *how* per-frame labels are wrong.

Every detector here is defined by a single per-frame accuracy, so two detectors
can be given the same accuracy and still differ in the only thing that turns out
to matter downstream: whether their errors are independent across views.

- `independent:p`  errors are i.i.d. per observation. Fusion averages them away.
- `viewbias:p`     errors are a deterministic function of (true class, viewing
                   sector). A surface seen repeatedly from one sector is
                   mislabelled *the same way* every time, so fusion cannot
                   average anything away and instead accumulates confidence in
                   the wrong class.
- `mixed:p:rho`    the dial between the two. A fraction `rho` of the error
                   budget is sector-correlated (as in `viewbias`) and the rest
                   is i.i.d. (as in `independent`), with the total error rate
                   held at `1 - p`. `rho = 0` is `independent:p`; `rho = 1` is
                   `viewbias:p` up to the calibration residual.

`viewbias` is calibrated against the actual observation distribution of a run so
that its realised accuracy matches the requested one. Without that step the
comparison would be confounded: corrupting a (class, sector) pair that happens
to carry 30% of all rays is a very different detector from one that corrupts a
pair carrying 0.3%.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .scene import N_CLASSES
from .sensor import N_SECTORS


class Detector:
    """Base class. Subclasses map true labels to observed labels."""

    name: str = "detector"

    def calibrate(self, counts: np.ndarray) -> None:
        """Optionally adapt to the observation histogram, shape (N_CLASSES+1, N_SECTORS)."""

    def observe(
        self, true_labels: np.ndarray, sectors: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        raise NotImplementedError


class OracleDetector(Detector):
    """Perfect labels. Establishes the ceiling the metric can actually reach."""

    name = "oracle"

    def observe(self, true_labels, sectors, rng):
        return true_labels.copy()


class RandomDetector(Detector):
    """Uniform labels. Establishes the floor: a mapper fed this must score at chance."""

    name = "random"

    def observe(self, true_labels, sectors, rng):
        return rng.integers(1, N_CLASSES + 1, size=true_labels.shape).astype(np.int8)


@dataclass
class IndependentDetector(Detector):
    """Correct with probability `accuracy`; otherwise a uniformly wrong class."""

    accuracy: float

    def __post_init__(self):
        self.name = f"independent:{self.accuracy:g}"

    def observe(self, true_labels, sectors, rng):
        out = true_labels.copy()
        wrong = rng.random(true_labels.shape) >= self.accuracy
        n_wrong = int(wrong.sum())
        if n_wrong:
            offset = rng.integers(1, N_CLASSES, size=n_wrong)
            out[wrong] = ((true_labels[wrong] - 1 + offset) % N_CLASSES + 1).astype(np.int8)
        return out


@dataclass
class ViewBiasDetector(Detector):
    """Deterministically wrong on a calibrated subset of (class, sector) pairs.

    Same headline accuracy as `IndependentDetector`, radically different
    behaviour under fusion.
    """

    accuracy: float
    seed: int = 0
    corrupt: np.ndarray = field(default_factory=lambda: np.zeros((N_CLASSES + 1, N_SECTORS), bool))

    def __post_init__(self):
        self.name = f"viewbias:{self.accuracy:g}"

    def calibrate(self, counts: np.ndarray) -> None:
        self.corrupt = _select_corrupt_pairs(counts, 1.0 - self.accuracy, self.seed)

    def observe(self, true_labels, sectors, rng):
        return _apply_sector_bias(true_labels, sectors, self.corrupt)


@dataclass
class MixedDetector(Detector):
    """A fraction `rho` of errors sector-correlated, the rest independent.

    The correlated part corrupts a calibrated subset of (class, sector) pairs
    carrying a share `rho * (1 - accuracy)` of all observations. The remaining
    observations are then flipped i.i.d. at whatever rate brings the total error
    back to exactly `1 - accuracy`, so every point on the `rho` dial has the
    same expected per-frame accuracy and differs only in error structure.
    """

    accuracy: float
    rho: float
    seed: int = 0
    corrupt: np.ndarray = field(default_factory=lambda: np.zeros((N_CLASSES + 1, N_SECTORS), bool))
    iid_rate: float = 0.0

    def __post_init__(self):
        self.name = f"mixed:{self.accuracy:g}:{self.rho:g}"
        self.iid_rate = 1.0 - self.accuracy

    def calibrate(self, counts: np.ndarray) -> None:
        total = counts.sum()
        if total == 0:
            return
        error = 1.0 - self.accuracy
        self.corrupt = _select_corrupt_pairs(counts, self.rho * error, self.seed)
        correlated_share = float(counts[self.corrupt].sum() / total)
        clean_share = 1.0 - correlated_share
        self.iid_rate = (error - correlated_share) / clean_share if clean_share > 0 else 0.0

    def observe(self, true_labels, sectors, rng):
        out = _apply_sector_bias(true_labels, sectors, self.corrupt)
        clean = ~self.corrupt[true_labels, sectors]
        flip = clean & (rng.random(true_labels.shape) < self.iid_rate)
        n_flip = int(flip.sum())
        if n_flip:
            offset = rng.integers(1, N_CLASSES, size=n_flip)
            out[flip] = ((true_labels[flip] - 1 + offset) % N_CLASSES + 1).astype(np.int8)
        return out


def _select_corrupt_pairs(counts: np.ndarray, target: float, seed: int) -> np.ndarray:
    """Pick (class, sector) pairs whose observation share sums to just under `target`."""
    corrupt = np.zeros((N_CLASSES + 1, N_SECTORS), bool)
    total = counts.sum()
    if total == 0 or target <= 0.0:
        return corrupt
    shares = counts / total

    # Greedy subset-sum over a deterministically shuffled pair order: take a
    # pair whenever it does not overshoot the error budget. Many small pairs
    # means the realised rate lands within a fraction of a point of target.
    pairs = [(c, s) for c in range(1, N_CLASSES + 1) for s in range(N_SECTORS)]
    order = np.random.default_rng(seed).permutation(len(pairs))

    budget = 0.0
    for i in order:
        c, s = pairs[i]
        share = shares[c, s]
        if share == 0.0 or budget + share > target:
            continue
        corrupt[c, s] = True
        budget += share
    return corrupt


def _apply_sector_bias(
    true_labels: np.ndarray, sectors: np.ndarray, corrupt: np.ndarray
) -> np.ndarray:
    out = true_labels.copy()
    wrong = corrupt[true_labels, sectors]
    if wrong.any():
        # The confusion depends on the sector, so the bias is not a single
        # global relabelling that a downstream consumer could undo.
        offset = 1 + (sectors[wrong].astype(np.int64) % (N_CLASSES - 1))
        out[wrong] = ((true_labels[wrong] - 1 + offset) % N_CLASSES + 1).astype(np.int8)
    return out


def parse_detector(spec: str, seed: int = 0) -> Detector:
    """Build a detector from a CLI spec such as `viewbias:0.85`."""
    name, _, arg = spec.partition(":")
    name = name.strip().lower()

    if name == "oracle":
        return OracleDetector()
    if name == "random":
        return RandomDetector()
    if name in {"independent", "viewbias"}:
        if not arg:
            raise ValueError(f"detector '{name}' needs an accuracy, e.g. '{name}:0.85'")
        accuracy = float(arg)
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError(f"accuracy must be in [0, 1], got {accuracy}")
        if name == "independent":
            return IndependentDetector(accuracy)
        return ViewBiasDetector(accuracy, seed=seed)
    if name == "mixed":
        acc_s, _, rho_s = arg.partition(":")
        if not acc_s or not rho_s:
            raise ValueError("detector 'mixed' needs an accuracy and a rho, e.g. 'mixed:0.85:0.5'")
        accuracy, rho = float(acc_s), float(rho_s)
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError(f"accuracy must be in [0, 1], got {accuracy}")
        if not 0.0 <= rho <= 1.0:
            raise ValueError(f"rho must be in [0, 1], got {rho}")
        return MixedDetector(accuracy, rho, seed=seed)

    raise ValueError(
        f"unknown detector '{spec}'. Expected one of: oracle, random, independent:<p>, viewbias:<p>, "
        "mixed:<p>:<rho>"
    )
