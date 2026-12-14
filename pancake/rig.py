"""腕を 1 ms ごとに動かす土台。制御が見てよいのは「4096 分割に丸めた、遅れのある角度」と自分の指令だけ。

1. 推定器：丸めた角度から、角度・速さ・外乱（加速度）を推定する（外乱つき状態推定器。帯域 W）。
2. 制御：計算トルクの形  tau = M(q)(a_d + Kp e + Kd e') + C q' + g 。上限は停動トルク。
   学習した振りは力の上限を使い切る指令なので、実際の角度は指令から離れる（軌道の追従ではない）。
"""
import numpy as np
import mujoco
from .scene import build, Ids, place_cake, rel

DT = 0.001                       # 制御の 1 周期
QZ = 2 * np.pi / 4096            # 角度センサーの刻み
W, DELAY = 120.0, 2              # 推定器の帯域 [rad/s]・読みの遅れ [ms]（採点の前に固定）


class Rig:
    def __init__(self, visual=False, dt=0.0005, cake_geom="cylinder", w=W, delay=DELAY, plate=None):
        self.m, self.p = build(visual=visual, dt=dt, cake_geom=cake_geom, plate=plate)
        self.ids, self.d, self.arm = Ids(self.m), mujoco.MjData(self.m), mujoco.MjData(self.m)
        self.sub, self.w, self.delay = int(round(DT / dt)), w, delay
        self.M, self.on_step = np.zeros((self.m.nv, self.m.nv)), None
        c = self.ids.cake
        self._ct = (self.m.geom_contype + self.m.geom_conaffinity > 0) & np.isin(self.m.geom_bodyid, [self.ids.pan, c] + ([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "plate")] if plate else []))
        self._cy = (self.m.geom_bodyid == c) & (self.m.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER)

    # ---- 場面 ----
    def reset(self, item, q0, seed=0):
        m, d, ids, p = self.m, self.d, self.ids, self.p
        r, h, mass = p["cake_r"] * item["size"], p["cake_h"], item["mass"]
        m.body_mass[ids.cake] = mass
        m.body_inertia[ids.cake] = [mass * (3 * r**2 + h**2) / 12] * 2 + [mass * r**2 / 2]
        m.geom_friction[self._ct, 0], m.geom_solref[self._ct, 1] = item["mu"], item["damp"]
        m.geom_size[self._cy, 0] = r
        m.geom_rbound[self._cy] = np.hypot(r, m.geom_size[self._cy, 1])
        mujoco.mj_setConst(m, d)
        mujoco.mj_resetData(m, d)
        d.qpos[ids.q[1:4]] = q0
        place_cake(m, d, ids, item["xy"])
        self.off = np.random.default_rng(seed).uniform(0, QZ, 6)     # 丸めの位相は場面ごとに違う
        q = d.qpos[ids.q].copy()
        self.qh, self.vh, self.dh, self.buf = q.copy(), np.zeros(6), np.zeros(6), [q] * (self.delay + 1)

    def save(self):
        sp = mujoco.mjtState.mjSTATE_INTEGRATION
        s = np.zeros(mujoco.mj_stateSize(self.m, sp))
        mujoco.mj_getState(self.m, self.d, s, sp)
        return s, self.qh.copy(), self.vh.copy(), self.dh.copy(), list(self.buf)

    def load(self, z):
        mujoco.mj_setState(self.m, self.d, z[0], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.m, self.d)
        self.qh, self.vh, self.dh, self.buf = z[1].copy(), z[2].copy(), z[3].copy(), list(z[4])

    # ---- 1 周期 ----
    def tick(self, qd, vd, ad, kp=2500.0, kd=100.0, reject=False):
        """肩・肘・手首の目標（角度・速さ・加速度）へ 1 ms 動かす。戻り値＝関節が受けた外からのトルク（3 つ）。"""
        m, d, a, v = self.m, self.d, self.arm, self.ids.v
        self.buf = self.buf[1:] + [d.qpos[self.ids.q].copy()]
        y = np.round((self.buf[0] + self.off) / QZ) * QZ - self.off
        e, w = y - self.qh, self.w
        self.qh += 3 * w * DT * e; self.vh += 3 * w * w * DT * e; self.dh += w**3 * DT * e
        a.qpos[:] = d.qpos; a.qpos[self.ids.q] = self.qh; a.qpos[self.ids.cq:self.ids.cq + 3] = [0, 0, 5]   # 円板を知らない腕だけの模型
        a.qvel[:] = 0; a.qvel[v] = self.vh
        mujoco.mj_kinematics(m, a); mujoco.mj_comPos(m, a); mujoco.mj_crb(m, a); mujoco.mj_comVel(m, a)
        mujoco.mj_passive(m, a); mujoco.mj_rne(m, a, 0, a.qfrc_bias); mujoco.mj_fullM(m, a, self.M)
        Mi, b = self.M[np.ix_(v, v)], a.qfrc_bias[v] - a.qfrc_passive[v]
        Qd, Vd, Ad = np.zeros(6), np.zeros(6), np.zeros(6)
        Qd[1:4], Vd[1:4], Ad[1:4] = qd, vd, ad
        acc = Ad + kp * (Qd - self.qh) + kd * (Vd - self.vh)
        if reject: acc -= np.clip(self.dh, -60, 60)
        u = np.clip(Mi @ acc + b, -self.p["stall"], self.p["stall"])
        d.ctrl[:] = u
        ext = np.zeros(3)
        for _ in range(self.sub):
            mujoco.mj_step(m, d)
            ext += d.qfrc_constraint[v[1:4]] / self.sub
            if self.on_step: self.on_step(self)
        am = np.linalg.solve(Mi, u - b) + self.dh
        self.qh += self.vh * DT + am * DT * DT / 2; self.vh += am * DT
        return ext

    # ---- 判定 ----
    def dropped(self):
        return self.d.xpos[self.ids.cake][2] < 0.02

    def seated(self, side):
        """フライパンの中に平らに載っているか。side=+1 は最初の面が上、-1 は裏返し。"""
        c, up = rel(self.d, self.ids)
        return bool(np.hypot(*c[:2]) < self.p["pan_r"] and abs(c[2] - self.p["cake_h"] / 2) < 0.004 and up * side > 0.9)
