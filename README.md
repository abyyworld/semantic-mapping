# semantic-mapping

A labeller that is right more often can still build a worse 3D map, if it keeps making the same mistake from the same viewing angle.

[![Two maps of one simulated room being built, wrong blocks in red. Right 70% of the time with random mistakes: scattered red specks, score 0.560. Right 85% of the time with the same mistake from the same angle: solid red patches, score 0.502.](media/two_maps.webp)](media/two_maps.mp4)

This is not a new effect. Counting linked observations as separate evidence is a known problem ([related work](docs/details.md#related-work)). What this repo adds is a controlled test: accuracy is held fixed and only the pattern of the errors changes.

## What was found

A simulated camera circles a made-up room, and a fake labeller names what each point is (floor, wall, table and so on). The map combines those labels as if each were independent. "Map score" is mIoU, the overlap between the map and the true room, where higher is better.

The picture is room 0 of the study. Averages over all 10 rooms:

| labeller | accuracy per frame | map score |
| --- | ---: | ---: |
| random errors | 70% | 0.547 |
| random errors | 85% | 0.620 |
| same errors from the same angle | 85% | 0.479 |

- At 85% accuracy, the angle-linked errors cost 0.142 of map score, on 10 of 10 layouts.
- The 85% linked labeller built a worse map than the 70% random one on all 10.
- Its confidence was less trustworthy: calibration error 0.098, against 0.031 with random errors.
- A crude fix recovers about 40% of the gap, but lowers the score when errors are random and does not fix the confidence problem.

The score counts hidden insides of objects that no camera can see, so on the one layout where it was tried, even a perfect labeller gets 0.656, not 1.0.

## How to run it

Tested on a Mac with Python 3.12 (3.10 or newer is needed).

```bash
git clone https://github.com/abyyworld/semantic-mapping
cd semantic-mapping
make install-locked     # pinned versions, the same ones CI uses
make test               # 63 tests
make check              # 7 checks on one room, a few seconds
make study              # 10 rooms, about 13 s here, must match study/study.json
make sweep              # one-room table, written to results/sweep.md
```

To run one setup yourself:

```bash
. .venv/bin/activate
semmap run mixed:0.85:0.5 --scene conf/scenes/room_v1.yaml --fusion bayes_sector --seed 3
```

To rebuild the picture (needs ffmpeg and macOS fonts):

```bash
.venv/bin/pip install pillow
.venv/bin/python scripts/make_two_maps.py render
```

Docker and Windows steps are in [docs/details.md](docs/details.md#reproduce). They were not tried for this page.

## What is real and what isn't

- **All simulated:** the room, the camera and the labeller. There is no neural network, real dataset or robot.
- The angle-linked labeller is an extreme, simplified error model. How big the effect is for a real model is not shown.
- One room size, one camera path, one map resolution, ten seeds.
- The map always assumes 70% labeller accuracy, even for the 85% ones. This affects the calibration numbers.
- The pass thresholds were chosen after seeing results. They catch regressions and are not statistical tests.
- Per-object-type results are noisy, so trust the overall numbers.
- The picture draws the walls folded out flat and shortened. "Wrong blocks" counts mapped blocks with the wrong name.

Full write-up and limits: [docs/details.md](docs/details.md). How the effect works: [docs/CORRELATED_ERROR.md](docs/CORRELATED_ERROR.md). All numbers: [study/STUDY.md](study/STUDY.md).

## Credits and licence

MIT, see [LICENSE](LICENSE). The code was written for this repo; papers are cited for ideas, not code.

[![ci](https://github.com/abyyworld/semantic-mapping/actions/workflows/ci.yml/badge.svg)](https://github.com/abyyworld/semantic-mapping/actions/workflows/ci.yml)
