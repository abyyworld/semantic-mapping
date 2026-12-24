# Why a more accurate detector can build a worse map

This note walks through the mechanism behind the results in the
[README](../README.md). Multi-seed numbers come from
[`study/STUDY.md`](../study/STUDY.md) (10 seeds, `semmap study`); single-scene
numbers come from `semmap sweep --scene conf/scenes/room_v1.yaml` (seed 0). Both
are re-derived in CI on every push.

The underlying point, that fusing correlated observations as if they were
independent produces overconfident estimates, is long established (see the
[related-work section](details.md#related-work)). What follows is a measurement of it in a setting
where the correlation can be dialled while accuracy is held fixed.

## The observation

Ten seeds, mean ± standard deviation:

| detector | frame accuracy | map mIoU | mIoU (observed) | ECE | mean confidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| `independent:0.7` | 0.700 | 0.547 ± 0.025 | 0.747 ± 0.017 | 0.033 ± 0.003 | 0.906 |
| `independent:0.85` | 0.850 | 0.620 ± 0.032 | 0.900 ± 0.005 | 0.031 ± 0.004 | 0.949 |
| `viewbias:0.85` | 0.850 | 0.479 ± 0.030 | 0.639 ± 0.042 | 0.098 ± 0.010 | 0.956 |

The 85%-accurate correlated detector produces a worse map than the 70%-accurate
independent one on all ten seeds. Ranking the two by per-frame accuracy would
pick the wrong one.

## The mechanism

Per-voxel semantic fusion accumulates log-likelihoods:

```
log P(c | z_1..z_n)  =  const + log P(c) + sum_i log P(z_i | c)
```

The sum is exact only if `z_1..z_n` are conditionally independent given the
voxel's class `c`. When they are, `n` observations carry `n` observations' worth
of evidence and the posterior concentrates on the truth. When they are not, the
sum still grows linearly in `n`; it just grows toward whatever the errors agree
on.

The detectors are built to differ in exactly this:

- **`independent:p`**: each observation is correct with probability `p`,
  drawn independently. The assumption holds exactly.
- **`viewbias:p`**: error is a deterministic function of
  `(true class, viewing sector)` over 16 sectors (8 azimuth x 2 elevation). A
  surface observed twice from the same sector is mislabelled identically both
  times. Conditioned on class and sector, the observations have zero variance.
- **`mixed:p:rho`**: a share `rho` of the error budget is correlated as in
  `viewbias` and the rest is independent, so `rho` moves continuously between
  the two at fixed accuracy.

The geometry is what lets correlated error accumulate. Averaged over the ten
seeds, an observed voxel receives 7.6 observations but from a median of only 2
distinct sectors, and 22% of observed voxels are seen from a single sector.
Under `viewbias`, the repeated observations from one sector are a single draw
counted several times, and fusion reads the repetition as corroboration.

This is why the failure is confident rather than merely wrong. The posterior's
concentration is driven by `n`, and `n` is real: the rays genuinely arrived. It
is the information content that is overcounted. Mean confidence is 0.949 under
independent error and 0.956 under correlated error, while observed-voxel mIoU
drops from 0.900 to 0.639. ECE rises from 0.031 to 0.098.

## Ruling out "it is just a harder noise model"

The matched-accuracy pair addresses this directly. Paired within each seed (same
scene, same trajectory, same rays, same number of observations, realised
accuracy within 0.3 points):

| paired difference | mean ± sd | min | max | seeds |
| --- | ---: | ---: | ---: | ---: |
| mIoU, `independent:0.85` minus `viewbias:0.85` | +0.142 ± 0.025 | +0.109 | +0.184 | 10/10 |
| ECE, `viewbias:0.85` minus `independent:0.85` | +0.067 ± 0.012 | +0.047 | +0.084 | 10/10 |

The matching is deliberate. `viewbias` is calibrated against the run's own
observation histogram: corrupting a `(class, sector)` pair that carries 30% of
all rays is a very different detector from one carrying 0.3%, so the pairs are
chosen to hit the requested error rate on this run's distribution. Without that
step the comparison would confound error rate with error structure.

The `rho` dial gives the dose-response view:

| rho | 0 | 0.25 | 0.5 | 0.75 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mIoU | 0.620 | 0.565 | 0.536 | 0.514 | 0.479 |
| ECE | 0.031 | 0.039 | 0.059 | 0.080 | 0.098 |

## Where the damage lands

Per-class IoU loss, `independent:0.85` minus `viewbias:0.85`, over ten seeds:

| class | floor | wall | table | chair | shelf | box |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mean loss | +0.066 | +0.087 | +0.212 | +0.126 | +0.158 | +0.202 |
| sd | 0.046 | 0.032 | 0.121 | 0.084 | 0.193 | 0.108 |
| seeds worse | 9/10 | 10/10 | 10/10 | 9/10 | 8/10 | 10/10 |

The free-standing object classes lose roughly twice as much IoU on average as
floor and wall. This is *not* explained by viewing diversity: per class, voxels
are seen from a similar number of distinct sectors (means of 2.2 to 2.5 for
every class, and floor has the largest share seen from a single sector, 0.34;
see the per-class table in [`study/STUDY.md`](../study/STUDY.md)). A plausible
explanation, not tested here, is class size: floor and wall voxels far
outnumber object voxels, so the same share of mislabelled floor or wall voxels
adds many false positives to a small object class's IoU while barely denting
the large class's own. The per-class effect is also noisy: which pairs get
corrupted is a discrete draw, and on seed 0 alone `shelf` even improved
(+0.05). That is why the CI gates are written on mIoU and ECE, not on any
single class.

If the pattern held for real detectors, the classes a manipulation-oriented
semantic map exists for (small objects to grasp or avoid) would be the ones
hurt most, but this synthetic study does not establish that.

## A crude mitigation

`bayes_sector` fusion averages log-likelihoods within a sector and multiplies
only across sectors, so many rays from one direction count as one piece of
evidence. Paired over ten seeds:

| | mIoU change | ECE |
| --- | ---: | ---: |
| `viewbias:0.85` with `bayes_sector` instead of `bayes` | +0.058 ± 0.029 (10/10) | 0.099 (was 0.098) |
| `independent:0.85` with `bayes_sector` instead of `bayes` | -0.026 ± 0.005 (10/10) | 0.117 (was 0.031) |

It recovers about 40% of the correlated-error gap, at a small accuracy cost when
errors really are independent, and it does not improve calibration in either
case. A sector is a coarse proxy for "correlated"; principled options are
covariance-intersection-style fusion under unknown correlation, or learned
fusion and calibration as in recent semantic-mapping work. All of them need some
estimate of how correlated a real detector is.

## What to take from this

1. **Per-frame segmentation accuracy does not order map quality** once errors
   are correlated across views.
2. **Report calibration next to accuracy.** ECE separated the matched detectors
   by about 3x and is what a downstream planner needs in order to distrust a
   voxel.
3. **The independence assumption is testable.** For a real model, bin per-frame
   errors by viewing direction relative to the surface and check whether the
   conditional error rates are flat. The `rho` dial gives a way to read the
   answer in terms of map quality.

## Limits

The scenes are synthetic and the detectors are noise models. That is what makes
it possible to hold accuracy fixed while varying only error structure, but it
means the magnitude of the effect for any particular network and dataset is not
established here. `viewbias` is an extreme: its errors depend only on
(class, sector) and are shared across all instances of a class. Real
segmentation error sits somewhere along the dial, and where is an empirical
question.
