"""Score 3D shapes twice, after rigid alignment and with one fitted scale, and compare the two rankings.

    python score_shapes.py --references REF_DIR --predictions modelA=DIR[,DIR2] --predictions modelB=DIR --out scores.csv

REF_DIR holds one mesh per object. Every prediction folder holds one mesh per object under the same file name (the extension may differ).
Several folders for one model are several generation seeds; their scores are averaged. Needs numpy, scipy and trimesh.

For every object:
  1. prediction and reference are each centred on their bounding box and divided by its longest edge;
  2. the prediction is turned to the best of 24 axis-aligned rotations (a short rigid ICP from each) and refined by ICP that matches points
     in both directions: once rigidly, once with one scale for the whole mesh fitted together with the rotation and the shift;
  3. Chamfer distance (not squared, average of the two directions) compares 10,000 points per surface;
  4. F-score (out of 100, threshold 0.5% of the longest edge) compares 200,000 points of each surface with 1,000,000 of the other. With few points
     even an exact copy scores far below 100, because the nearest sampled point is often farther away than the threshold.

References are used as they are stored. The longest edge of a bounding box depends on which way a mesh faces, so say in the paper which way your
references face. A reference without a prediction, or an unreadable mesh, stops the run. Predictions without a reference are not scored; their number is printed.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ALIGNMENTS, METRICS = ("rigid", "fitted_scale"), ("chamfer", "fscore")
POINTS = 10_000  # per surface, for the Chamfer distance
THRESHOLD, F_POINTS, F_QUERIES = 0.005, 1_000_000, 200_000  # F-score; the longest edge of the box has length 1
ICP_SEED, SHORT, FULL, SCALE_BOUNDS = 54321, (2000, 20), (4000, 100), (0.5, 2.0)  # (points, largest number of updates)
MESH_FILES = (".glb", ".gltf", ".obj", ".ply", ".stl", ".off")
PRED, REF = 0, 1


def load(path) -> np.ndarray:
    """The triangles of a mesh file (n x 3 x 3), scene nodes joined, nothing merged or repaired."""
    m = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError("no triangles")
    return np.asarray(m.vertices, dtype=np.float64)[np.asarray(m.faces, dtype=np.int64)]


def to_unit_box(tri: np.ndarray) -> np.ndarray:
    lo, hi = tri.min((0, 1)), tri.max((0, 1))
    if not (hi - lo).max() > 0:
        raise ValueError("the mesh has no extent")
    return (tri - (lo + hi) / 2) / (hi - lo).max()


def sample(tri: np.ndarray, n: int, seed: int, side: int) -> np.ndarray:
    """n points, uniform by area; prediction and reference use independent random streams."""
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    if not area.sum() > 0:
        raise ValueError("the mesh has no surface area")
    rng = np.random.default_rng(np.random.SeedSequence([seed, side]))
    t = tri[rng.choice(len(tri), size=n, p=area / area.sum())]
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def axis_rotations() -> list[np.ndarray]:
    out = []
    for perm in itertools.permutations(range(3)):
        for sign in itertools.product((1.0, -1.0), repeat=3):
            r = np.zeros((3, 3))
            r[range(3), perm] = sign
            if np.linalg.det(r) > 0:
                out.append(r)
    return out


def fit(src: np.ndarray, dst: np.ndarray, with_scale: bool):
    """Least-squares dst ~ s R src + t (Umeyama 1991), with s = 1 unless with_scale."""
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    u, d, vt = np.linalg.svd(xd.T @ xs / len(src))
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2] = -1.0
    r = u @ np.diag(sign) @ vt
    s = float((d * sign).sum() / float((xs ** 2).sum() / len(src))) if with_scale else 1.0
    return s, r, md - s * r @ ms


def icp(src: np.ndarray, dst: np.ndarray, start: np.ndarray, updates: int, with_scale: bool, tol: float = 0.0):
    """ICP with matches in both directions, from the rotation `start`. Returns (final error, s, R, t)."""
    tree, cur = cKDTree(dst), src @ start.T
    s_tot, r_tot, t_tot, previous = 1.0, start, np.zeros(3), float("inf")
    for step in range(updates + 1):
        d1, i1 = tree.query(cur)
        d2, i2 = cKDTree(cur).query(dst)
        err = 0.5 * (float(d1.mean()) + float(d2.mean()))
        if step == updates or abs(previous - err) < tol:
            break
        previous = err
        a, b = np.concatenate([cur, cur[i2]]), np.concatenate([dst[i1], dst])
        s, r, t = fit(a, b, with_scale)
        bounded = min(max(s_tot * s, SCALE_BOUNDS[0]), SCALE_BOUNDS[1])
        if bounded != s_tot * s:  # keep the rotation, refit the shift for the bounded scale
            s = bounded / s_tot
            t = b.mean(0) - s * r @ a.mean(0)
        cur, s_tot, r_tot, t_tot = s * cur @ r.T + t, bounded, r @ r_tot, s * r @ t_tot + t
    return err, s_tot, r_tot, t_tot


def ordered(p: np.ndarray) -> np.ndarray:
    """The same points sorted along a space-filling curve: the searches below run faster, the distances are identical."""
    q = ((p - p.min(0)) / (np.ptp(p, axis=0).max() + 1e-9) * 1023).astype(np.uint64)
    key = np.zeros(len(p), np.uint64)
    for bit, axis in itertools.product(range(10), range(3)):
        key |= ((q[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return p[np.argsort(key, kind="stable")]


def dense(tri: np.ndarray, side: int):
    """F_POINTS points in a search tree, and the first F_QUERIES of them."""
    x = sample(tri, F_POINTS, ICP_SEED, side)
    return ordered(x[:F_QUERIES]), cKDTree(ordered(x))


def score(pred: np.ndarray, ref: np.ndarray) -> dict:
    """{"rigid": (Chamfer, F-score), "fitted_scale": (Chamfer, F-score), "scale": fitted scale} for the triangles of one pair."""
    p, g = to_unit_box(pred), to_unit_box(ref)
    a, b = sample(p, SHORT[0], ICP_SEED, PRED), sample(g, SHORT[0], ICP_SEED, REF)
    _, _, r, t = min((icp(a, b, start, SHORT[1], False) for start in axis_rotations()), key=lambda x: x[0])
    p = p @ r.T + t
    a, b = sample(p, FULL[0], ICP_SEED, PRED), sample(g, FULL[0], ICP_SEED, REF)
    out, y, (g_points, g_tree) = {}, sample(g, POINTS, 0, REF), dense(g, REF)
    for name in ALIGNMENTS:
        _, s, r, t = icp(a, b, np.eye(3), FULL[1], name == "fitted_scale", tol=1e-9)
        q = p @ (s * r).T + t
        x = sample(q, POINTS, 0, PRED)
        chamfer = (float(cKDTree(y).query(x)[0].mean()) + float(cKDTree(x).query(y)[0].mean())) / 2
        q_points, q_tree = dense(q, PRED)
        precision, recall = (float((tree.query(points)[0] < THRESHOLD).mean()) for tree, points in ((g_tree, q_points), (q_tree, g_points)))
        out[name] = (chamfer, 100 * 2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    out["scale"] = s
    return out


def _task(task):
    key, pred, ref = task
    try:
        return key, score(load(pred), load(ref)), None
    except Exception as e:  # reported with its files, and the run stops
        return key, None, f"{pred} against {ref}: {type(e).__name__}: {e}"


def files(folder: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in sorted(folder.iterdir()):
        if f.suffix.lower() in MESH_FILES and not f.name.startswith("."):
            if f.stem in out:
                raise SystemExit(f"two meshes named {f.stem} in {folder}")
            out[f.stem] = str(f)
    if not out:
        raise SystemExit(f"no meshes in {folder}")
    return out


def show(rows: dict, models: dict[str, int], objects: list[str]) -> None:
    for k, metric in enumerate(METRICS):
        mean = {a: {m: float(np.mean([rows[o, m, s][a][k] for o in objects for s in range(n)])) for m, n in models.items()} for a in ALIGNMENTS}
        order = {a: sorted(models, key=lambda m: mean[a][m] * (-1 if k else 1)) for a in ALIGNMENTS}
        rigid, fitted = (order[a] for a in ALIGNMENTS)
        print(f"\n{metric}, mean of {len(objects)} objects ({'higher' if k else 'lower'} is better)")
        print(f"  {'model':20s} {'rigid alignment':>18s} {'fitted scale':>18s}")
        for m in rigid:
            print(f"  {m:20s} {mean['rigid'][m]:12.4f} (#{rigid.index(m) + 1}) {mean['fitted_scale'][m]:12.4f} (#{fitted.index(m) + 1})")
        moved = [f"{a} / {b}" for a, b in itertools.combinations(models, 2) if (rigid.index(a) < rigid.index(b)) != (fitted.index(a) < fitted.index(b))]
        print("  pairs whose order changes: " + (", ".join(moved) if moved else "none"))
    print("\nmedian fitted scale: " + ", ".join(f"{m} {np.median([rows[o, m, s]['scale'] for o in objects for s in range(n)]):.3f}" for m, n in models.items()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--predictions", action="append", required=True, metavar="MODEL=DIR[,DIR2]")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--limit", type=int, default=None, help="first N objects only")
    a = ap.parse_args()
    refs, folders = files(a.references), {}
    for item in a.predictions:
        model, _, dirs = item.partition("=")
        if not dirs or model in folders:
            raise SystemExit(f"--predictions {item!r}: expected MODEL=DIR[,DIR2], each model once")
        folders[model] = [files(Path(d)) for d in dirs.split(",")]
    objects = sorted(refs)[: a.limit]
    tasks = [((o, m, s), f.get(o), refs[o]) for o in objects for m, fs in folders.items() for s, f in enumerate(fs)]
    missing = [k for k, p, _ in tasks if p is None]
    if missing:
        raise SystemExit(f"{len(missing)} predictions are missing, first: {missing[:5]}")
    extra = sum(len(set(f) - set(refs)) for fs in folders.values() for f in fs)
    if extra:
        print(f"note: {extra} predictions have no reference and are not scored", file=sys.stderr)
    for x in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(x, "1")
    rows, failed = {}, []
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for n, (key, r, error) in enumerate(pool.imap_unordered(_task, tasks), 1):
            if error:
                failed.append(error)
            rows[key] = r
            if n % 50 == 0:
                print(f"{n}/{len(tasks)}", file=sys.stderr, flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(tasks)} pairs could not be scored, nothing was written:\n" + "\n".join(failed[:20]))
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["object", "model", "seed", "alignment", "chamfer", "fscore"])
        w.writerows([o, m, s, al, *map(repr, rows[o, m, s][al])] for (o, m, s), _, _ in tasks for al in ALIGNMENTS)
    show(rows, {m: len(fs) for m, fs in folders.items()}, objects)
    print("\n->", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
