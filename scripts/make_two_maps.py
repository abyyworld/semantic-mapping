"""The README picture: the same room mapped twice, from a real run of this repo's code.

Needs the project installed (make install-locked), plus pillow in that environment, ffmpeg
and the macOS system fonts.

    .venv/bin/pip install pillow
    .venv/bin/python scripts/make_two_maps.py render     # or: sheet, frame 9.5

Room 0 is mapped with `independent:0.7` and `viewbias:0.85`, one camera frame at a time.
The final scores are checked against study/study.json before anything is drawn, and the
10-room averages on screen are read from that file.
"""

import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from visual_kit import BG, GOOD, INK, MUTED, RED, Stage, main, mix, ramp  # noqa: E402,F401

from semantic_mapping.detectors import parse_detector  # noqa: E402
from semantic_mapping.evaluate import RunConfig, geometry_for  # noqa: E402
from semantic_mapping.mapper import MapperConfig, VoxelMap  # noqa: E402
from semantic_mapping.metrics import evaluate_map  # noqa: E402
from semantic_mapping.scene import CLASS_NAMES, N_CLASSES  # noqa: E402
from semantic_mapping.sensor import N_SECTORS  # noqa: E402

SEED = 0
TAGS = {"independent70": "independent:0.7", "viewbias85": "viewbias:0.85"}
SECONDS, BUILD, VERDICT = 13.0, 8.2, 8.7
STUDY = json.loads((ROOT / "study" / "study.json").read_text())


def build(tag):
    """The same loop as semantic_mapping.evaluate.run, keeping the map after every frame."""
    cfg = RunConfig.from_yaml(
        str(ROOT / "conf" / "scenes" / "room_v1.yaml"), detector=TAGS[tag], fusion="bayes", seed=SEED
    )
    scene, frames = geometry_for(cfg)
    counts = np.zeros((N_CLASSES + 1, N_SECTORS), dtype=np.int64)
    for f in frames:
        np.add.at(counts, (f.hit_labels.astype(np.int64), f.hit_octants), 1)
    detector = parse_detector(cfg.detector, seed=SEED)
    detector.calibrate(counts)
    vmap = VoxelMap(scene.shape, MapperConfig(assumed_accuracy=cfg.assumed_accuracy))
    rng = np.random.default_rng(SEED + 1)
    steps, right, total = [], 0, 0
    for i, f in enumerate(frames):
        seen_as = detector.observe(f.hit_labels, f.hit_octants, rng)
        right += int((seen_as == f.hit_labels).sum())
        total += seen_as.size
        vmap.integrate(f.hit_voxels, seen_as, f.free_voxels, f.hit_octants)
        m = vmap.result()
        score = evaluate_map(
            scene, m.labels, m.occupied, m.confidence, m.n_obs, right / total, total, i + 1
        ).semantic_miou
        seen = (m.n_obs > 0) & m.occupied
        wrong = seen & (m.labels != scene.labels)
        steps.append((score, int(wrong.sum()), seen, wrong))
    assert abs(score - STUDY["per_seed"][str(SEED)][tag]["semantic_miou"]) < 1e-6, (tag, score)
    print(f"{tag}: room {SEED} score {score:.6f} (matches study.json), wrong blocks {steps[-1][1]}")
    return scene, steps


(SCENE, LEFT), (_, RIGHT) = build("independent70"), build("viewbias85")
ROOMS = STUDY["per_seed"].values()
AVG_L = np.mean([r["independent70"]["semantic_miou"] for r in ROOMS])
AVG_R = np.mean([r["viewbias85"]["semantic_miou"] for r in ROOMS])
LOST = sum(r["viewbias85"]["semantic_miou"] < r["independent70"]["semantic_miou"] for r in ROOMS)

# ------------------------------------------------------------------ the room as blocks
NX, NY, _ = SCENE.shape
WALL_SQUASH = 0.6  # the four walls are folded out flat and drawn shorter, so every one shows
WALL_GAP = 2
COLOURS = {  # calm colours for what the map thinks a block is; red is kept for "wrong"
    "floor": (70, 82, 102),
    "wall": (132, 144, 164),
    "table": (64, 132, 214),
    "chair": (38, 176, 158),
    "shelf": (146, 130, 222),
    "box": (214, 184, 112),
}
PALETTE = np.array([BG] + [COLOURS[n] for n in CLASS_NAMES], dtype=float)
ELEV = math.radians(42)


def room_blocks():
    """Every block that can be seen, with where its top and sides go on screen (block units).

    The floor and furniture stay where they are. The four walls are folded out flat around
    the floor, so no wall hides anything and no wrong wall block is left off the picture.
    """
    solid, labels = SCENE.occupancy, SCENE.labels
    wall = CLASS_NAMES.index("wall") + 1
    blocks = []  # (voxel, box as x0, x1, y0, y1, z0, z1)
    for x, y, z in zip(*np.nonzero(solid)):
        x, y, z = int(x), int(y), int(z)
        if labels[x, y, z] != wall:
            blocks.append(((x, y, z), (x, x + 1, y, y + 1, z, z + 1)))
            continue
        lo = WALL_GAP + (z - 1) * WALL_SQUASH
        hi = lo + WALL_SQUASH
        if x in (0, NX - 1) and 0 < y < NY - 1:
            a, b = (-hi, -lo) if x == 0 else (NX + lo, NX + hi)
            blocks.append(((x, y, z), (a, b, y, y + 1, 0, 1)))
        elif y in (0, NY - 1):
            a, b = (-hi, -lo) if y == 0 else (NY + lo, NY + hi)
            blocks.append(((x, y, z), (x, x + 1, a, b, 0, 1)))
    return blocks


BLOCKS = room_blocks()
VOXELS = tuple(np.array([b[0][i] for b in BLOCKS]) for i in range(3))
BOXES = np.array([b[1] for b in BLOCKS], dtype=float)
OCCUPIED = SCENE.occupancy


def draw_room(s, cx, cy, az, step, fade, cam_angle):
    """Blocks drawn back to front."""
    scale = 5.6
    ca, sa, se, ce = math.cos(az), math.sin(az), math.sin(ELEV), math.cos(ELEV)

    def project(x, y, z):  # block units to screen; larger depth is nearer the viewer
        x, y = x - NX / 2, y - NY / 2
        u, v = x * ca - y * sa, x * sa + y * ca
        return cx + scale * u, cy + scale * (v * se - z * ce), v * ce + z * se

    _, _, seen, wrong = step
    colour = PALETTE[SCENE.labels]
    colour[wrong] = RED
    # blocks the map has not seen yet (or has let go of at the loop) are a faint ghost
    ghost = np.array(BG) + (PALETTE[SCENE.labels] - np.array(BG)) * 0.28
    colour = (ghost + (colour - ghost) * (seen * fade)[..., None])[VOXELS]

    x0, x1, y0, y1, z0, z1 = BOXES.T
    wall = SCENE.labels[VOXELS] == CLASS_NAMES.index("wall") + 1
    depth = project((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)[2] - 1000 * wall
    for i in np.argsort(depth, kind="stable"):
        x, y, z = (int(v[i]) for v in VOXELS)
        a, b, c, d, e, f = BOXES[i]
        base = colour[i]
        flat = bool(wall[i])

        def face(pts, shade):
            col = tuple(int(min(255, k * shade)) for k in base)
            s.poly([project(*p)[:2] for p in pts], col)

        if flat or not (z + 1 < OCCUPIED.shape[2] and OCCUPIED[x, y, z + 1]):
            face([(a, c, f), (b, c, f), (b, d, f), (a, d, f)], 1.0 if flat else 1.12)
        if flat:
            continue
        if not OCCUPIED[x, y + 1, z]:  # the side facing the viewer
            face([(a, d, e), (b, d, e), (b, d, f), (a, d, f)], 0.72)
        side = x - 1 if sa < 0 else x + 1
        if 0 <= side < NX and not OCCUPIED[side, y, z]:
            edge = a if sa < 0 else b
            face([(edge, c, e), (edge, d, e), (edge, d, f), (edge, c, f)], 0.5)

    # the camera, on its real circle (radius 2.0 m, height 1.2 m)
    def on_orbit(a, z=12):
        return project(NX / 2 + 20 * math.cos(a), NY / 2 + 20 * math.sin(a), z)[:2]

    for k in range(0, 72, 2):
        s.line([on_orbit(k * math.tau / 72), on_orbit((k + 1) * math.tau / 72)], INK, 2, 0.35)
    for k in range(14):  # a short tail so the motion reads
        s.line([on_orbit(cam_angle - 0.05 * k), on_orbit(cam_angle - 0.05 * (k + 1))], INK, 5, 0.9 * (1 - k / 14))
    px, py = on_orbit(cam_angle)
    s.line([(px, py), on_orbit(cam_angle, 1)], INK, 2, 0.5)
    s.dot(px, py, 11, INK, outline=BG, width=3)
    s.dot(px, py, 4, BG)


def faded(colour, a):
    """Fade by mixing towards the background (text alpha does not work on this canvas)."""
    return mix(BG, colour, min(max(a, 0.0), 1.0))


def draw(s, t):
    k = min(len(LEFT) - 1, int(t / BUILD * len(LEFT)))
    end = ramp(t, VERDICT, VERDICT + 0.5)
    out = ramp(t, SECONDS - 0.45, SECONDS - 0.02)  # fade back towards the start
    az = math.radians(-6)  # a still view keeps the file small; the camera and blocks move
    cam = math.tau * min(t / BUILD, 1.0) + math.tau * max(t - BUILD, 0) / (SECONDS - BUILD)

    if end < 0.5:
        title = faded(INK, 1 - 2 * end)
        s.text(640, 44, "which one builds the better map?", 40, title, bold=True, anchor="mm")
    else:
        title = faded(INK, 2 * end - 1)
        s.text(640, 44, "more often right, worse map.", 48, title, bold=True, anchor="mm")

    s.rect(639, 84, 2, 550, (58, 68, 86))
    for cx, steps, head, sub, verdict, mark in (
        (320, LEFT, "right 70% of the time", "random mistakes", "better", GOOD),
        (960, RIGHT, "right 85% of the time", "same mistake from the same angle", "worse", RED),
    ):
        s.text(cx, 100, head, 40, bold=True, anchor="mm")
        s.text(cx, 140, sub, 30, MUTED, anchor="mm")
        draw_room(s, cx, 349, az, steps[k], 1 - out, cam)
        score, n_wrong = steps[k][0], steps[k][1]
        s.text(cx - 46, 596, "map score", 28, faded(MUTED, 1 - out), anchor="rs")
        s.text(cx - 30, 596, f"{score:.3f}", 58, faded(INK, 1 - out), bold=True, anchor="ls")
        if end * (1 - out) > 0.05:
            s.chip(cx + 122, 552, verdict, faded(mark, end * (1 - out)), 30, end * (1 - out))
        label = f"wrong blocks: {n_wrong}"
        w = s.width(label, 28) + 30
        s.rect(cx - w / 2, 609, 18, 18, faded(RED, 1 - out), 3)
        s.text(cx - w / 2 + 30, 618, label, 28, faded(INK, 1 - out), anchor="lm")
    if end * (1 - out) > 0.05:
        line = f"average of 10 rooms: {AVG_L:.3f} against {AVG_R:.3f}. the 85% one lost in {LOST} of 10."
        s.text(640, 657, line, 28, faded(INK, end * (1 - out)), anchor="mm")
    s.note(f"simulation. room {SEED} of the study. walls folded out flat. higher score is better.")


if __name__ == "__main__":
    sounds = [(VERDICT, "bell")]
    main(draw, SECONDS, "two_maps", sounds, out=str(ROOT / "media"))
