"""測定。 python -m pancake.evaluate reader            … 手応えの読み取り器を作る（1800 場面）
         python -m pancake.evaluate table SEED N [J] … 比べる行を全部、同じ N 場面（揺らぎ J 通り）で測る
"""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(k, "1")
import argparse, json, pathlib
from multiprocessing import Pool
import numpy as np
from .rig import Rig
from .motion import flip, knots, move, probe, probe_plan
from .sense import Reader, noisy, LINE

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
SW = json.load(open(DATA / "swings.json", encoding="utf-8"))
_rig, _plan = {}, {}
SETS = {"1": ("fixed", "fixed", "soft"), "2": ("fixed2", "bouncy2", "soft2")}      # 対照の 1 本／跳ねる物用／跳ねにくい物用


def scenes(seed, n):
    """重さ 20〜80 g・摩擦 0.2〜0.8・大きさ ±15%・置き位置 ±15 mm・接触の減衰 0.2〜0.8。"""
    g = np.random.default_rng(seed); u = g.uniform; out = []
    for _ in range(n):
        xy = u(-.015, .015, 2)
        out.append(dict(xy=xy, mass=.04 * u(.5, 2.), mu=u(.2, .8), size=u(.85, 1.15), damp=u(.2, .8)))
    return out


def jitter(item, seed, k):
    """同じ場面のごく小さな揺らぎ（±1 mm・±2%）。k=0 はそのまま。"""
    if k == 0: return item
    g = np.random.default_rng([seed, k]); f = 1 + g.uniform(-.02, .02, 4)
    return dict(xy=item["xy"] + g.uniform(-.001, .001, 2), mass=item["mass"] * f[0], mu=item["mu"] * f[1], size=item["size"] * f[2], damp=item["damp"] * f[3])


def get(dt=.0005, geom="cylinder"):
    k = (dt, geom)
    if k not in _rig:
        _rig[k] = Rig(dt=dt, cake_geom=geom); _plan[k] = probe_plan(_rig[k], knots(SW["fixed"])[0][0])
    return _rig[k], _plan[k]


def job_probe(a):
    item, seed = a; r, pl = get(); r.reset(item, pl[0][0], seed); return probe(r, pl)


def job_scene(a):
    item, seed, rows, kw, one = a; r, pl = get(**kw); o = {}
    for k, x in (("formula", "formula"), ("nominal", "nominal"), ("fixed", one[0])):      # 1 回返し
        if k in rows: r.reset(item, knots(SW[x])[0][0], seed); o[k] = flip(r, SW[x], 1)
    if "noprobe" in rows: r.reset(item, knots(SW[one[0]])[0][0], seed); o["noprobe"] = flip(r, SW[one[0]], 3)
    if "three" in rows:                                             # 確かめ → 同じ状態から 2 本の振りを両方試す
        r.reset(item, pl[0][0], seed); ok, E = probe(r, pl); z = r.save(); o["stay"], o["E"] = ok, E
        for k in dict.fromkeys(one):
            r.load(z); o["3" + k] = flip(r, SW[k], 3) if ok and move(r, knots(SW[k])[0][0]) else 0
    return o


def table(pool, seed, n, jit=1, rows=("formula", "nominal", "fixed", "noprobe", "three"), out=None, one=SETS["1"], **kw):
    S = scenes(seed, n); J = [(jitter(s, seed * 1000 + i, k), seed * 10000 + i * 10 + k, rows, kw, one) for i, s in enumerate(S) for k in range(jit)]
    R = pool.map(job_scene, J, chunksize=2); sh = (n, jit); T = {}
    for k in ("formula", "nominal", "fixed"):
        if k in rows: T["1回返し " + {"formula": "式だけ", "nominal": "ばらつきなしの探索", "fixed": "ばらつき込みの探索"}[k]] = np.array([r[k] for r in R]).reshape(sh) >= 1
    if "noprobe" in rows: T["3回連続 ④確かめなし＋固定"] = np.array([r["noprobe"] for r in R]).reshape(sh) >= 3
    res = {}
    if "three" in rows:
        rd, E = {q: Reader.load(DATA / f"reader_{q:.2f}.npz") for q in (.02, .10)}, np.array([r["E"] for r in R]); f, b, s = (np.array([r["3" + k] for r in R]) >= 3 for k in one); z = np.array([j[0]["damp"] for j in J])
        h = {q: rd[q](noisy(E, q, np.random.default_rng([seed, int(q * 1000)]))) for q in (.02, .10)}
        T["3回連続 ④'確かめ＋固定（対照）"] = f.reshape(sh)
        for q in h: T[f"3回連続 ⑤手応えで使い分け（雑音{q:.2f}）"] = np.where(h[q] >= LINE, s, b).reshape(sh)
        T["3回連続 ⑥教えて使い分け（上限）"] = np.where(z >= LINE, s, b).reshape(sh)
        res = dict(stay=float(np.mean([r["stay"] for r in R])), hit={str(q): float(((h[q] >= LINE) == (z >= LINE)).mean()) for q in h})
    g = np.random.default_rng(0); B = g.integers(0, n, (4000, n)); print(f"場面 {n}（種 {seed}）×揺らぎ {jit} {kw or ''}", res)
    for k, v in T.items(): m = v.mean(1); ci = np.percentile(m[B].mean(1), (2.5, 97.5)); res[k] = [float(m.mean()), *map(float, ci)]; print(f"★ {k}: {m.mean()*100:.1f}%  [{ci[0]*100:.1f}, {ci[1]*100:.1f}]", flush=True)
    if "three" in rows:
        K = [k for k in T if k.startswith("3回連続") and "④確" not in k]
        for k in K[1:]:
            d = T[k].mean(1) - T[K[0]].mean(1); ci = np.percentile(d[B].mean(1), (2.5, 97.5)); se = d.std() / n**.5
            res["差 " + k] = [float(d.mean()), float(se), *map(float, ci)]; print(f"★ 差 {k} − 対照: {d.mean()*100:+.1f} ポイント 標準誤差 {se*100:.1f} [{ci[0]*100:+.1f}, {ci[1]*100:+.1f}] 良くなった場面 {(d > 0).sum()}・悪くなった場面 {(d < 0).sum()}", flush=True)
    if out:
        raw = {k: v.astype(int).tolist() for k, v in T.items()}
        if "three" in rows: raw.update(h02=h[.02].round(4).tolist(), h10=h[.10].round(4).tolist())
        raw["items"] = [[*map(float, j[0]["xy"]), j[0]["mass"], j[0]["mu"], j[0]["size"], j[0]["damp"]] for j in J]
        json.dump(raw, open(str(out).replace(".json", "_raw.json"), "w", encoding="utf-8"), ensure_ascii=False)
        json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return T


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd"); a.add_argument("seed", type=int, nargs="?"); a.add_argument("n", type=int, nargs="?"); a.add_argument("jit", type=int, nargs="?", default=1)
    a.add_argument("--dt", type=float, default=.0005); a.add_argument("--geom", default="cylinder"); a.add_argument("--np", type=int, default=6); a.add_argument("--out"); a.add_argument("--set", default="1"); a.add_argument("--rows", default="formula,nominal,fixed,noprobe,three"); a = a.parse_args()
    with Pool(a.np) as pool:
        if a.cmd == "reader":
            S = scenes(31001, 1800); R = pool.map(job_probe, [(s, 31001_0000 + i) for i, s in enumerate(S)], chunksize=5); E, y = np.array([r[1] for r in R]), np.array([s["damp"] for s in S])
            print("確かめで残った", sum(r[0] for r in R), "/ 1800"); g = np.random.default_rng(1); t = np.arange(1800) < 900
            for q, ev in ((.02, 1), (.05, 1), (.1, 1), (.2, 1), (.5, 1), (.02, 4), (.05, 4), (.1, 4), (.2, 4), (.02, 10), (.05, 10), (.1, 10), (.2, 10)):
                N = noisy(E, q, g, ev); h = Reader().fit(N[t], y[t])(N[~t]); b = y[~t] >= LINE; r = np.argsort(np.argsort(h)); k = b.sum()
                print(f"雑音 {q:.2f} N·m 毎秒 {1000//ev} 回: 見分ける力 {(r[b].sum() - k*(k-1)/2)/k/(len(b)-k):.2f} 2択の当たり {((h >= LINE) == b).mean():.2f}", flush=True)
            for q in (.02, .10): Reader().fit(noisy(E, q, g), y).save(DATA / f"reader_{q:.2f}.npz")          # 読み取り器は雑音の水準ごとに作る
        else: table(pool, a.seed, a.n, a.jit, tuple(a.rows.split(",")), a.out, SETS[a.set], dt=a.dt, geom=a.geom)
