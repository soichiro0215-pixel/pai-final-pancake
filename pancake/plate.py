"""付け足しの技：フライパンから 20 cm 先の低い皿（高さ 6 cm）へ、裏返さずに投げて盛る。
 python -m pancake.plate train SEED STATE.json  → 2 段の探索（1 つの条件で形を見つける → 条件を変えながら直す）
 python -m pancake.plate test SEED N            → 新しい N 場面の成功率
3 回続けて返す課題とは別の技。採点の主張には混ぜない。"""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(k, "1")
import json, sys, time
from multiprocessing import Pool
import numpy as np
import mujoco
from .evaluate import DATA, scenes
from .motion import follow, hermite, knots
from .rig import Rig

PLATE = (0.62, float(os.environ.get("PLATE_H", .06)))                             # 皿の中心（前後, 高さ）[m]
MU = np.array([-.5, .5, -.1, .1, .05, -.1, .2, .1, 1.5, -1.0, 0., -.4, .4, 0, .30, .15, .30])
SD = np.array([.35, .35, .2, .2, .25, .35, .35, .4, 2.0, 2.0, 2.0, .3, .3, .15, .08, .05, .08])
LOW, NOSE = float(os.environ.get("LOW", .17)), np.deg2rad(float(os.environ.get("NOSE", 45)))                       # フライパンをこれより下げない・前下がりはここまで（床すれすれまで下げる見苦しい振りかぶりを防ぐ）
_r = {}


def rig(**kw):
    k = json.dumps(kw)
    if k not in _r: _r[k] = Rig(plate=PLATE, **kw)
    return _r[k]


def served(r):
    """皿の上に、元の面を上にして平らに止まっているか。"""
    p, R = r.d.xpos[r.ids.cake], r.d.xmat[r.ids.cake].reshape(3, 3); v = r.d.qvel[r.ids.cv:r.ids.cv + 6]
    return bool(np.hypot(p[0] - PLATE[0], p[1]) < .065 and abs(p[2] - PLATE[1] - .0045) < .006 and R[2, 2] > .95 and np.abs(v).max() < .1)


def toss(a):
    """戻り値＝（報酬, 成功）。報酬＝皿の高さを通るときの近さ・傾き・止まったか。"""
    x, item, seed = a; r = rig(); d, ids = r.d, r.ids; Q, V, T = knots(x); lo, hi = ids.rng[1:4, 0] + .02, ids.rng[1:4, 1] - .02
    if np.any(Q < lo) or np.any(Q > hi): return -5 - float(np.clip(lo - Q, 0, None).sum() + np.clip(Q - hi, 0, None).sum()), False
    r.reset(item, Q[0], seed); z = dict(gap=9., hit=None, pen=0., up=1., ugly=0.)

    def f(t):
        p, P = d.xpos[ids.cake], d.xpos[ids.pan]; g = float(np.hypot(p[0] - PLATE[0], p[1])); z["gap"] = min(z["gap"], np.hypot(g, max(0, PLATE[1] - p[2])))
        if z["hit"] is None and p[2] < PLATE[1] + .03 and p[0] > P[0] + .05: z["hit"], z["up"] = g, d.xmat[ids.cake].reshape(3, 3)[2, 2]
        if P[0] > PLATE[0] - .15 and P[2] < PLATE[1] + .06: z["pen"] = max(z["pen"], P[0] - PLATE[0] + .15)          # フライパンと皿の重なり
        z["ugly"] = max(z["ugly"], 5 * (LOW - P[2]), np.arcsin(np.clip(-d.xmat[ids.pan].reshape(3, 3)[2, 0], -1, 1)) - NOSE)
        z["pen"] = max(z["pen"], .04 - P[2], .10 - P[0]); return hermite(Q, V, T, t)
    follow(r, f, T[-1] + .9); ok = served(r); p = d.xpos[ids.cake]; s = -4 * min(z["gap"], .5)
    if z["hit"] is not None: s += 1.5 - 8 * min(z["hit"], .2) + z["up"]
    if np.hypot(p[0] - PLATE[0], p[1]) < .065 and p[2] > PLATE[1]: s += 1.5
    return float(s + 3 * ok - 20 * max(z["pen"], 0) - 12 * max(z["ugly"], 0)), ok and z["ugly"] <= 0.02


def rate(pool, x, S, base=5_000_000): return int(sum(q[1] for q in pool.map(toss, [(x, s, base + i) for i, s in enumerate(S)], chunksize=5)))


def train(pool, seed, st, n1=25, n2=24):
    nom = dict(xy=np.zeros(2), mass=.05, mu=.5, size=1., damp=.5); V = scenes(seed + 1, 200)
    z = json.load(open(st)) if os.path.exists(st) else None; mu, sd, best, n, i0 = (np.array(z["mu"]), np.array(z["sd"]), np.array(z["best"]), z["n"], z["it"] + 1) if z else (MU.copy(), SD.copy(), MU.copy(), -1, 0)
    for it in range(i0, n1 + n2):
        t = time.time(); g = np.random.default_rng([seed, it]); one = it < n1; pop, K = (144, 2) if one else (32, 24); X = mu + sd * g.normal(size=(pop, 17)); X[0], X[1] = mu, best; S = [nom] * K if one else scenes(int(g.integers(1 << 30)), K)
        R = np.array(pool.map(toss, [(x, s, it * 100 + i) for x in X for i, s in enumerate(S)], chunksize=12)).reshape(pop, K, 2); sc = R[..., 0].mean(1) + 5 * R[..., 1].mean(1); o = np.argsort(-sc)[:12 if one else 7]
        mu = .4 * mu + .6 * X[o].mean(0); sd = .4 * sd + .6 * X[o].std(0) + SD * (.02 if one else .008); m = f"{it:2d} {'1条件' if one else 'ばらつき'} 最高 {sc.max():.2f} 上位 {R[o, :, 1].mean():.2f} 平均 {R[..., 1].mean():.2f}"
        if one: best = X[o[0]].copy()
        if it == n1 - 1: mu, sd = X[o].mean(0), SD * .2; n = rate(pool, mu, V); best = mu.copy(); m += f" 検証 {n}/200"
        elif not one and (it - n1) % 4 == 3:
            k = rate(pool, mu, V); m += f" 検証 {k}/200"
            if k > n: best, n = mu.copy(), k; m += " ★更新"
        json.dump(dict(mu=mu.tolist(), sd=sd.tolist(), best=best.tolist(), n=int(n), it=it), open(st, "w")); print(m, f"{time.time() - t:.0f}s", flush=True)
    json.dump(dict(x=best.tolist(), val=int(n)), open(DATA / "plate.json", "w"))


if __name__ == "__main__":
    with Pool(6) as pool:
        if sys.argv[1] == "train": train(pool, int(sys.argv[2]), sys.argv[3])
        else: n = int(sys.argv[3]); print("★ 皿に盛る", rate(pool, json.load(open(DATA / "plate.json"))["x"], scenes(int(sys.argv[2]), n), 6_000_000), "/", n)
