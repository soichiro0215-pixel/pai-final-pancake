"""強化学習（方策探索・交差エントロピー法）：1 回の振り＝1 エピソード。報酬だけから、軌道を決める 17 個の数を直す。
 python -m pancake.train NAME START GROUP ITERS      GROUP = all / soft（減衰 0.5 以上）/ bouncy（0.5 未満）
毎回 24 場面を引き直し、32 候補を同じ場面の組で比べ、上位 7 つへ分布を寄せる。4 回ごとに別の 240 場面で検証し、上回ったときだけ採る。"""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(k, "1")
import json, pathlib, sys, time
from multiprocessing import Pool
import numpy as np
from .evaluate import DATA, SW, get, scenes
from .motion import follow, hermite, knots
from .scene import rel
from .sense import LINE

SD = np.array([.35, .35, .25, .25, .3, .35, .35, .4, 1.2, 1.2, 1.5, .35, .35, .15, .08, .05, .08])
OK = {"all": lambda s: True, "soft": lambda s: s["damp"] >= LINE, "bouncy": lambda s: s["damp"] < LINE}


def pick(seed, group, n):
    S = [s for s in scenes(seed, 4 * n + 60) if OK[group](s)]
    assert len(S) >= n
    return S[:n]


def episode(a):
    """報酬：高く上がる・裏返って着地する・中心に落ちる・最後に載っている（＋3）・机や腕の根元に近づかない。"""
    x, item, seed = a; rig, _ = get(); m, d, ids = rig.m, rig.d, rig.ids; Q, V, T = knots(x)
    lo, hi = ids.rng[1:4, 0] + .02, ids.rng[1:4, 1] - .02
    if np.any(Q < lo) or np.any(Q > hi): return -5 - float(np.clip(lo - Q, 0, None).sum() + np.clip(Q - hi, 0, None).sum()), False
    rig.reset(item, Q[0], seed); z = dict(free=0., fly=False, land=None, top=0., pen=0.)

    def step():
        c, up = rel(d, ids); g = d.contact.geom[:d.ncon]
        if not np.any(m.geom_bodyid[g] == ids.cake):
            z["free"] += .001; z["top"] = max(z["top"], c[2]); z["fly"] |= z["free"] > .04
        else:
            if z["free"] > .04 and z["fly"] and z["land"] is None: z["land"] = (up, np.hypot(*c[:2]))
            z["free"] = 0.
        z["pen"] = max(z["pen"], .04 - d.xpos[ids.pan][2], .10 - d.xpos[ids.pan][0])

    def f(t): step(); return hermite(Q, V, T, t)
    ok = follow(rig, f, T[-1] + .6) and rig.seated(-1); c, up = rel(d, ids); s = 2 * min(z["top"], .2)
    if z["land"]: s += (1 - z["land"][0]) - 1.5 * min(z["land"][1] / rig.p["pan_r"], 2) * (z["land"][0] < .5)
    if np.hypot(*c[:2]) < rig.p["pan_r"] and abs(c[2] - rig.p["cake_h"] / 2) < .004: s += .5 + (1 - up)
    return float(s + 3 * ok - 20 * max(z["pen"], 0)), ok


def rate(pool, x, S, base): return int(sum(r[1] for r in pool.map(episode, [(x, s, base + i) for i, s in enumerate(S)], chunksize=5)))


def train(pool, name, start, group, iters, seed, state, pop=32, K=24):
    V = pick(seed + 1, group, 240); st = pathlib.Path(state) / f"train_{name}.json"; mu = np.array(SW[start]); sd = SD * .25
    if st.exists(): z = json.load(open(st)); mu, sd, best, n, i0 = np.array(z["mu"]), np.array(z["sd"]), np.array(z["best"]), z["n"], z["it"] + 1
    else: best, n, i0 = mu.copy(), rate(pool, mu, V, 1_000_000), 0; print(name, "出発点 検証", n, "/240", flush=True)
    for it in range(i0, iters):
        t = time.time(); g = np.random.default_rng([seed, it]); X = mu + sd * g.normal(size=(pop, 17)); X[0], X[1] = mu, best; S = pick(int(g.integers(1 << 30)), group, K)
        R = np.array(pool.map(episode, [(x, s, it * 100 + i) for x in X for i, s in enumerate(S)], chunksize=12)).reshape(pop, K, 2); o = np.argsort(-(R[..., 0].mean(1) + 5 * R[..., 1].mean(1)))[:7]
        mu = .5 * mu + .5 * X[o].mean(0); sd = .5 * sd + .5 * X[o].std(0) + SD * .008; s = f"{name} {it:2d} 上位 {R[o, :, 1].mean():.2f} 平均 {R[..., 1].mean():.2f}"
        if it % 4 == 3:
            k = rate(pool, mu, V, 1_000_000); s += f" 検証 {k}/240"
            if k > n: best, n = mu.copy(), k; s += " ★更新"
        json.dump(dict(mu=mu.tolist(), sd=sd.tolist(), best=best.tolist(), n=n, it=it), open(st, "w")); print(s, f"{time.time() - t:.0f}s", flush=True)
    return best


if __name__ == "__main__":
    name, start, group, iters, seed, state = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
    with Pool(6) as pool: x = train(pool, name, start, group, iters, seed, state)
    SW2 = json.load(open(DATA / "swings.json", encoding="utf-8")); SW2[name] = x.tolist(); json.dump(SW2, open(DATA / "swings.json", "w")); print("★", name, "を保存", flush=True)
