"""追加の実験：振る前に 22 度傾けて戻し、円板を縁へ寄せる。縁の角が立った円板と、丸い円板の両方で測る。
 python -m pancake.settle SEED N      … 縁ごとに N 場面・3 回続けて返す（レポートの値は SEED=34500 N=300）
A＝傾けない・いつもの振り ／ B＝毎回傾ける・いつもの振り ／ C＝手応えで読む → 毎回傾ける → 2 本の振りから選ぶ"""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(k, "1")
import sys
from multiprocessing import Pool
import numpy as np
from .evaluate import DATA, SW, scenes
from .motion import follow, hermite, knots, move, probe, probe_plan, quintic
from .rig import Rig
from .sense import LINE, Reader, noisy

TILT = np.deg2rad(22)
_r = {}


class EdgeRig(Rig):
    """丸い縁（球 12 個の輪）のときも、大きさの条件を輪の半径に効かせる。"""
    def __init__(self, geom, **kw):
        super().__init__(cake_geom=geom, **kw); self.balls = (self.m.geom_bodyid == self.ids.cake) & (self.m.geom_type == 2) & (self.m.geom_contype > 0); self.p0 = self.m.geom_pos.copy()

    def reset(self, item, q0, seed=0):
        if self.balls.any(): h, r = self.p["cake_h"] / 2, self.p["cake_r"]; self.m.geom_pos[self.balls] = self.p0[self.balls] * (r * item["size"] - h) / (r - h)
        super().reset(item, q0, seed)


def settle(r):
    """手首だけで先を下げ、0.3 秒待って戻す。"""
    q = r.qh[1:4].copy(); down = q + [0, 0, TILT]
    return all(follow(r, lambda t: quintic(a, b, t, T), n) for a, b, T, n in ((q, down, .30, .30), (down, down, 1, .30), (down, q, .30, .35)))


def flips(r, x, tilt, n=3):
    Q, V, T = knots(x)
    for k in range(n):
        if tilt and not settle(r): return k
        if not follow(r, lambda t: hermite(Q, V, T, t), T[-1] + .6) or not r.seated((-1) ** (k + 1)): return k
        if k + 1 < n and not move(r, Q[0], .7, 0.): return k + 1
    return n


def job(a):
    s, seed, g = a
    if g not in _r: r = EdgeRig(g); _r[g] = r, probe_plan(r, knots(SW["fixed"])[0][0])
    r, pl = _r[g]; o = []
    for tilt in (False, True): r.reset(s, knots(SW["fixed2"])[0][0], seed); o.append(flips(r, SW["fixed2"], tilt))
    r.reset(s, pl[0][0], seed); ok, E = probe(r, pl); z = r.save()
    for k in ("bouncy2", "soft2"): r.load(z); o.append(flips(r, SW[k], True) if ok and move(r, knots(SW[k])[0][0]) else 0)
    return o, E


def measure(pool, seed, n):
    S, rd, out = scenes(seed, n), Reader.load(DATA / "reader_0.02.npz"), {}
    for g, nm in (("spheres", "丸い縁"), ("cylinder", "角の立った縁")):
        Z = pool.map(job, [(s, seed * 1000 + i, g) for i, s in enumerate(S)], chunksize=1); R, E = np.array([z[0] for z in Z]), np.array([z[1] for z in Z])
        h = rd(noisy(E, .02, np.random.default_rng([seed, g == "spheres"]))); C = np.where(h >= LINE, R[:, 3], R[:, 2]); out[g] = np.column_stack([R[:, 0], R[:, 1], C])
        for k, t in enumerate(("A 傾けない・いつもの振り", "B 毎回傾ける・いつもの振り", "C 読む→傾ける→選ぶ")):
            v = out[g][:, k] >= 3; d = v.astype(float) - (R[:, 0] >= 3); print(f"★ {nm} {t}: {v.mean()*100:.1f}%" + (f"  A との差 {d.mean()*100:+.1f} ポイント 標準誤差 {d.std()/n**.5*100:.1f}" if k else ""), flush=True)
    return out


if __name__ == "__main__":
    with Pool(6) as p: measure(p, int(sys.argv[1]), int(sys.argv[2]))
