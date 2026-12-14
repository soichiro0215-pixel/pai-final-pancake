"""比べる相手：物理の式だけで作る振り（学習なし）。  python -m pancake.formula [SEED N]

滞空 T と落差 dh を決めると、離す瞬間に要る速さが決まる：
    上向き v_z = (g T^2 / 2 - dh) / T ,   回る速さ Omega = (pi - th0) / T      （th0＝離す瞬間の傾き）
姿勢・傾き・前後の速さ・ための長さを総当たりし、ヤコビ行列で関節の速さに直し、逆動力学で要るトルクを出す。
選ぶ基準は「要るトルクの最大が一番小さいこと」だけ。成功率や接触の計算は、振りを作る段では使わない。
T と dh の組ごとに 1 本できる。結果の表に載せた「式だけ」は、その中で成功率が一番高かった 1 本（相手に有利な選び方）。"""
import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(k, "1")
import itertools, sys
from multiprocessing import Pool
import numpy as np
import mujoco
from .evaluate import get, scenes
from .motion import flip, hermite
from .rig import Rig

G = 9.81


class Arm:
    """円板をどけた、腕だけの模型。"""
    def __init__(self):
        self.r = Rig(); self.m, self.p, self.ids = self.r.m, self.r.p, self.r.ids
        self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.d = mujoco.MjData(self.m); self.d.qpos[self.ids.cq + 2] = 3; self.j = self.ids.v[1:4]; self.jp, self.jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))

    def jac(self, q):
        m, d, i = self.m, self.d, self.ids; d.qpos[i.q[1:4]] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_jac(m, d, self.jp, self.jr, d.xpos[i.pan], i.pan)
        return d.xpos[i.pan].copy(), np.stack([self.jp[0, self.j], self.jp[2, self.j], self.jr[1, self.j]])

    def level_at(self, x, z, q):
        """フライパンを水平にして (x, z) に置く姿勢（ニュートン法）。"""
        a = np.array(q[:2], float)
        for _ in range(40):
            P, J = self.jac([a[0], a[1], -a.sum()]); e = np.array([P[0] - x, P[2] - z])
            if np.abs(e).max() < 3e-4: return np.array([*a, -a.sum()])
            a -= np.clip(np.linalg.lstsq(J[:2] @ np.array([[1, 0], [0, 1], [-1, -1]]), e, rcond=None)[0], -.3, .3)

    def torque(self, Q, V, T, n=30):
        """軌道に要るトルクの最大 ÷ 停動トルク。離すまでは円板の重さも足す。"""
        m, d, i, j = self.m, self.d, self.ids, self.j; w = 0.
        for t in np.linspace(T[0] + 1e-3, T[-1] - 1e-3, n):
            q, v, a = hermite(Q, V, T, t); d.qpos[i.q[1:4]] = q; d.qvel[:] = 0; d.qacc[:] = 0; d.qvel[j] = v; d.qacc[j] = a; mujoco.mj_inverse(m, d); u = d.qfrc_inverse[j].copy()
            if t < T[2]: mujoco.mj_jac(m, d, self.jp, self.jr, d.xpos[i.pan], i.pan); J = self.jp[:, j]; u += J.T @ (self.p["cake_m"] * (J @ a + [0, 0, G]))
            w = max(w, np.abs(u).max() / self.p["stall"])
        return w


def design(arg):
    T, dh = arg; A = Arm(); lo, hi = A.ids.rng[1:4, 0] + .03, A.ids.rng[1:4, 1] - .03; vz = (G * T * T / 2 - dh) / T; best = None
    tilt = np.sign(A.jac(np.zeros(3))[1][2, 2])                        # 手首を + に動かしたときの傾きの向き
    for l, e, th in itertools.product(np.arange(-1.4, 1.41, .14), np.arange(-1.4, 1.61, .14), (0, .25, .5, .75, 1.0)):
        for s in (-1, 1):
            q = np.array([l, e, -(l + e) + tilt * s * th])
            if np.any(q < lo) or np.any(q > hi): continue
            P, J = A.jac(q)
            if P[2] < .12 or P[0] < .18 or abs(np.linalg.det(J)) < 1e-4: continue
            for vx in (-.4, -.2, 0., .2):
                qd = np.linalg.solve(J, [vx, vz, s * (np.pi - th) / T])
                if np.abs(qd).max() > .95 * A.p["w0"]: continue
                qc = A.level_at(P[0] + vx * T, P[2] - dh, q)
                if qc is None or np.any(qc < lo) or np.any(qc > hi): continue
                for ta in (.15, .22, .3):
                    q0 = q - qd * ta / 2
                    if np.any(q0 < lo) or np.any(q0 > hi) or A.jac(q0)[0][2] < .05: continue
                    Q = np.array([[l, e, -(l + e)], q0, q, qc]); V = np.array([[0, 0, 0], [0, 0, 0], qd, [0, 0, 0.]]); N = np.cumsum([.15, .5, ta, T]); r = A.torque(Q, V, N)
                    if best is None or r < best["r"]: best = dict(r=float(r), tacc=ta, tilt=float(th), vx=vx, Q=Q.tolist(), V=V.tolist(), T=N.tolist())
    return best


def job(a): x, s, i = a; r, _ = get(); r.reset(s, np.array(x["Q"][0]), i); return flip(r, x, 1)


if __name__ == "__main__":
    seed, n = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (1, 100); S = scenes(seed, n); C = [(T, h) for T in (.22, .26, .3, .34, .38, .42, .46) for h in (0., .05, .1)]
    with Pool(6) as pool:
        for (T, h), b in zip(C, pool.map(design, C, chunksize=1)):
            if b: print(f"滞空 {T:.2f} s 落差 {h*100:.0f} cm 傾き {np.degrees(b['tilt']):.0f} 度: 要るトルク 上限の {b['r']:.2f} 倍  成功 {sum(pool.map(job, [(b, s, i) for i, s in enumerate(S)], chunksize=5))}/{n}", flush=True)
