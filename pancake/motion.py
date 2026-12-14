"""動き：確かめ（小さく 3 回跳ねさせる）と、ひと振り（17 個の数で決まる軌道）。"""
import numpy as np
import mujoco
from .rig import DT

HOPS, PERIOD, HEAD = 3, 360, 80          # 跳ねの回数・1 回の長さ [ms]・最初に静かに待つ長さ [ms]


def knots(x):
    """17 個の数 → 4 つの節点（構え → ため → 離す → 受ける）。手首は「水平＝-(肩+肘)」からの差で表す。"""
    if isinstance(x, dict): return tuple(np.array(x[k], float) for k in ("Q", "V", "T"))      # 式だけの振りは節点で持つ
    l0, e0, wl, we, ww, rl, re, rw, vl, ve, vw, cl, ce, cw, t1, t2, t3 = x
    Q = np.array([[l0, e0, -(l0 + e0)], [l0 + wl, e0 + we, -(l0 + e0) + ww], [rl, re, -(rl + re) + rw], [cl, ce, -(cl + ce) + cw]])
    return Q, np.array([[0, 0, 0], [0, 0, 0], [vl, ve, vw], [0, 0, 0.]]), np.cumsum([.15, max(t1, .08), max(t2, .06), max(t3, .08)])


def hermite(Q, V, T, t):
    if t <= T[0]: return Q[0], np.zeros(3), np.zeros(3)
    if t >= T[-1]: return Q[-1], np.zeros(3), np.zeros(3)
    i = np.searchsorted(T, t) - 1; h = T[i + 1] - T[i]; s = (t - T[i]) / h
    a, b, m, n = Q[i], Q[i + 1], V[i] * h, V[i + 1] * h
    return ((2*s**3-3*s**2+1)*a + (s**3-2*s**2+s)*m + (3*s**2-2*s**3)*b + (s**3-s**2)*n,
            ((6*s**2-6*s)*a + (3*s**2-4*s+1)*m + (6*s-6*s**2)*b + (3*s**2-2*s)*n) / h,
            ((12*s-6)*a + (6*s-4)*m + (6-12*s)*b + (6*s-2)*n) / h**2)


def quintic(a, b, t, h):
    s = min(t / h, 1.0); D = b - a
    return a + D*(10*s**3-15*s**4+6*s**5), D*(30*s**2-60*s**3+30*s**4)/h, D*(60*s-180*s**2+120*s**3)/h**2


def follow(rig, f, dur):
    t0 = rig.d.time
    for k in range(int(round(dur / DT))):
        rig.tick(*f(rig.d.time - t0))
        if rig.dropped(): return False
    return True


def move(rig, q, dur=0.6, hold=0.15):
    c = rig.qh[1:4].copy()
    return follow(rig, lambda t: quintic(c, q, t, dur), dur + hold)


def flip(rig, x, n=1, settle=0.6, back=0.7):
    """同じ振りを n 回続ける。戻り値＝続けて返せた回数。"""
    Q, V, T = knots(x)
    for k in range(n):
        if not follow(rig, lambda t: hermite(Q, V, T, t), T[-1] + settle): return k
        if not rig.seated((-1) ** (k + 1)): return k
        if k + 1 < n and not move(rig, Q[0], back, 0): return k + 1
    return n


def probe_plan(rig, q0, v0=0.35):
    """フライパンを 60 ms で上げ、20 ms で止め（円板だけが 1.5 mm ほど浮く）、待ってから戻す。
    手先の速さ → 関節の速さは、質量行列で重みづけたヤコビの逆（要る力が小さい組）で決める。"""
    m, ids = rig.m, rig.ids; j = ids.v[1:4]
    vz = np.zeros(PERIOD); vz[:60] = v0 * np.arange(1, 61) / 60; vz[60:80] = v0 * (1 - np.arange(1, 21) / 20)
    n = PERIOD - 230; s = np.sin(np.pi * (np.arange(n) + .5) / n) ** 2; vz[222:222 + n] = -vz.sum() * s / s.sum()
    vz = np.concatenate([np.zeros(HEAD), np.tile(vz, HOPS), np.zeros(60)])
    d = mujoco.MjData(m); jp, jr, M = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((m.nv, m.nv)); q, Q, V = np.array(q0, float), [], []
    for b in vz:
        d.qpos[ids.q[1:4]] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_crb(m, d)
        mujoco.mj_jac(m, d, jp, jr, d.xpos[ids.pan], ids.pan); mujoco.mj_fullM(m, d, M)
        Mi, J = np.linalg.inv(M[np.ix_(j, j)]), np.stack([jp[0, j], jp[2, j]])
        v = Mi @ J.T @ np.linalg.solve(J @ Mi @ J.T, [0, b]); Q.append(q.copy()); V.append(v); q = q + v * DT
    Q, V = np.array(Q), np.array(V)
    return Q, V, np.gradient(V, DT, axis=0)


def probe(rig, plan):
    """確かめ。戻り値＝（円板が残ったか、関節が受けたトルクの記録 [ms, 3]）。"""
    E = np.zeros((len(plan[0]), 3), "f4")
    for k, (q, v, a) in enumerate(zip(*plan)):
        E[k] = rig.tick(q, v, a, 900.0, 60.0, reject=True)
        if rig.dropped(): return False, E
    return rig.seated(1), E
