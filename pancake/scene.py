"""SO-101 ＋ フライパン ＋ 円板（パンケーキ）の場面を MjSpec で組む。

サーボ：標準の 7.4V 版 STS3215 の仕様（停動 1.91 N·m・無負荷 5.45 rad/s）に縛る。
  直流モータの特性 tau = tau_cmd - b*w（b = 1.91/5.45 = 0.35）を「力の上限＋関節の減衰」で表す。
  元の MJCF は 3.35 / 0.60 で同じ作り（=5.58 rad/s）なので、速度制限を別に足すと二重になる。
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):   # numpy より先に。1 プロセス 約 225MB の節約（子プロセスへも継がれる）
    os.environ.setdefault(_k, "1")
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.normpath(os.path.join(HERE, "../assets/so101/scene.xml"))
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
STALL, W0 = 1.91, 5.45

DEFAULT = dict(
    stall=STALL, w0=W0, dt=0.001,
    pan_r=0.065, pan_mass=0.060, pan_off=0.075, lip_h=0.014, lip_tilt=35.0,
    cake_r=0.0375, cake_h=0.009, cake_m=0.040, mu=0.4,
    solref=(0.006, 0.5), cake_geom="spheres", cake_xy=(0.0, 0.0),
    edit=None,     # 組み上がる前の場面に手を入れる関数（実験用）
    plate=None,    # 皿の中心 (x, z)。None なら置かない
    visual=True,   # False＝腕の見た目のメッシュを外す（計算だけのとき。質量は XML の inertial なので物理は同じ）
)


def _strip(spec):
    """見た目のメッシュを外す（計算用。1 プロセス 約 280MB の節約）。"""
    for b in spec.bodies:
        for g in list(b.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_MESH: spec.delete(g)
    for me in list(spec.meshes): spec.delete(me)


def _pan_frame():
    """qpos=0 の手先から、フライパンの位置・向き（gripper 本体の座標で）を決める。
    向き：x = 手先の伸びる向き、z = 面の法線（腕の曲がる面の中で手先に直角・上側）。"""
    sp = mujoco.MjSpec.from_file(XML)
    _strip(sp)
    m = sp.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "wrist_flex")
    R = d.xmat[g].reshape(3, 3)
    tool = R @ np.array([0, 0, -1.0])
    ax = d.xaxis[j]
    n = np.cross(tool, ax)
    if n[2] < 0:
        n = -n
    tool = tool - n * (tool @ n)
    tool /= np.linalg.norm(tool)
    n /= np.linalg.norm(n)
    Rw = np.column_stack([tool, np.cross(n, tool), n])
    return R.T @ (d.site_xpos[s] - d.xpos[g]), R.T @ Rw


def build(**kw):
    p = {**DEFAULT, **kw}
    spec = mujoco.MjSpec.from_file(XML)
    spec.option.timestep = p["dt"]
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 5
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    # 腕の部品どうしの当たりは使わない（フライパンと床と円板だけ）
    for b in spec.bodies:
        for g in b.geoms:
            if g.name != "floor":
                g.contype, g.conaffinity = 0, 0
    if not p["visual"]:
        _strip(spec)
    for j in spec.joints:
        if j.name in JOINTS:
            j.damping = np.array([p["stall"] / p["w0"], 0, 0])
    for a in list(spec.actuators):
        spec.delete(a)
    for n in JOINTS:
        a = spec.add_actuator(name=n, target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_motor()
        a.ctrllimited = True
        a.ctrlrange = [-p["stall"], p["stall"]]

    pos, R = _pan_frame()
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.flatten())
    pan = spec.body("gripper").add_body(name="pan", pos=pos + R[:, 0] * p["pan_off"], quat=quat)
    r, lip = p["pan_r"], p["lip_h"]
    con = dict(contype=1, conaffinity=2, condim=4, friction=[p["mu"], 0.002, 0.0001],
               solref=list(p["solref"]), solimp=[0.95, 0.99, 0.001, 0.5, 2], priority=1)
    dark, gm = [0.13, 0.13, 0.15, 1], p["pan_mass"]
    # 底（面は z=0。すり抜け防止に当たり判定は下へ 10mm 厚く、見た目は 3mm）
    pan.add_geom(name="pan_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[r, r, 0.005],
                 pos=[0, 0, -0.005], mass=1e-6, rgba=[0, 0, 0, 0], group=3, **con)
    pan.add_geom(name="pan_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, 0.0015, 0],
                 pos=[0, 0, -0.0015], mass=gm * 0.6, rgba=dark, contype=0, conaffinity=0)
    N, t = 20, np.deg2rad(p["lip_tilt"])
    for i in range(N):
        a = 2 * np.pi * i / N
        # 外へ傾いた縁：接線 y・縁の面の法線が内側上を向く
        er, et = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
        up = np.cos(t) * np.array([0, 0, 1]) + np.sin(t) * er
        nn = np.cross(et, up)
        Rl = np.column_stack([np.cross(et, up), et, up])
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rl.flatten())
        c = er * r + up * lip / 2 + nn * 0.0 + er * 0.002
        pan.add_geom(name=f"lip{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=[0.002, np.pi * (r + lip * np.sin(t)) / N * 1.05, lip / 2 + 0.001],
                     pos=c, quat=q, mass=gm * 0.2 / N, rgba=dark, **con)
    pan.add_geom(name="handle", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.005, 0, 0],
                 fromto=[-p["pan_off"] - 0.015, 0, 0.0, -r, 0, 0.0], mass=gm * 0.2,
                 rgba=[0.45, 0.25, 0.12, 1], contype=0, conaffinity=0)
    pan.add_site(name="pan", pos=[0, 0, 0], size=[0.002, 0, 0], group=4)

    cake = spec.worldbody.add_body(name="cake", pos=[0, 0, 1])
    cake.add_freejoint(name="cake")
    cr, h, mass = p["cake_r"], p["cake_h"], p["cake_m"]
    cc = dict(contype=2, conaffinity=1, condim=4, friction=[p["mu"], 0.002, 0.0001],
              solref=list(p["solref"]), solimp=[0.95, 0.99, 0.001, 0.5, 2])
    cake.explicitinertial = True
    cake.mass = mass
    cake.inertia = [mass * (3 * cr**2 + h**2) / 12] * 2 + [mass * cr**2 / 2]
    cake.ipos, cake.iquat = [0, 0, 0], [1, 0, 0, 0]
    vis = dict(type=mujoco.mjtGeom.mjGEOM_CYLINDER, contype=0, conaffinity=0)
    cake.add_geom(name="cake_top", size=[cr, h / 4, 0], pos=[0, 0, h / 4], rgba=[0.99, 0.90, 0.66, 1], **vis)
    cake.add_geom(name="cake_bot", size=[cr, h / 4, 0], pos=[0, 0, -h / 4], rgba=[0.72, 0.42, 0.15, 1], **vis)
    if p["cake_geom"] == "spheres":
        for i in range(12):
            a = 2 * np.pi * i / 12
            cake.add_geom(name=f"c{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[h / 2, 0, 0],
                          pos=[(cr - h / 2) * np.cos(a), (cr - h / 2) * np.sin(a), 0],
                          rgba=[0, 0, 0, 0], group=3, **cc)
    else:
        cake.add_geom(name="c0", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[cr, h / 2, 0],
                      rgba=[0, 0, 0, 0], group=3, **cc)
    if p["plate"]:
        (px, pz), R0 = p["plate"], 0.065
        pl = spec.worldbody.add_body(name="plate", pos=[px, 0, pz]); white = [0.96, 0.96, 0.94, 1]
        pl.add_geom(name="plate_floor", type=mujoco.mjtGeom.mjGEOM_BOX, size=[R0, R0, 0.005], pos=[0, 0, -0.005], rgba=[0, 0, 0, 0], group=3, **con)
        pl.add_geom(name="plate_vis", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[R0, 0.002, 0], pos=[0, 0, -0.002], rgba=white, contype=0, conaffinity=0)
        pl.add_geom(name="plate_leg", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.02, pz / 2, 0], pos=[0, 0, -pz / 2], rgba=[0.75, 0.72, 0.68, 1], contype=0, conaffinity=0)
        for i in range(20):                                     # 縁（低く、大きく開く）
            a, t2 = 2 * np.pi * i / 20, np.deg2rad(60); er, et = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]); up = np.cos(t2) * np.array([0, 0, 1]) + np.sin(t2) * er
            q = np.zeros(4); mujoco.mju_mat2Quat(q, np.column_stack([np.cross(et, up), et, up]).flatten())
            pl.add_geom(name=f"plate_lip{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0015, np.pi * (R0 + 0.013) / 20 * 1.08, 0.009], pos=er * R0 + up * 0.008, quat=q, rgba=white, **con)
    if p["edit"]: p["edit"](spec, p, con, cc)
    m = spec.compile()
    return m, p


class Ids:
    def __init__(s, m):
        n2i = lambda t, n: mujoco.mj_name2id(m, t, n)
        J, B = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY
        s.q = np.array([m.jnt_qposadr[n2i(J, n)] for n in JOINTS])
        s.v = np.array([m.jnt_dofadr[n2i(J, n)] for n in JOINTS])
        s.cq, s.cv = m.jnt_qposadr[n2i(J, "cake")], m.jnt_dofadr[n2i(J, "cake")]
        s.pan, s.cake, s.grip = n2i(B, "pan"), n2i(B, "cake"), n2i(B, "gripper")
        s.rng = m.jnt_range[[n2i(J, n) for n in JOINTS]]


def place_cake(m, d, ids, xy=(0, 0), h=0.009, lift=0.0002):
    """フライパンの底の上（フライパン座標 xy）に円板を置く。"""
    mujoco.mj_forward(m, d)
    R = d.xmat[ids.pan].reshape(3, 3)
    d.qpos[ids.cq:ids.cq + 3] = d.xpos[ids.pan] + R @ np.array([xy[0], xy[1], h / 2 + lift])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    d.qpos[ids.cq + 3:ids.cq + 7] = q
    d.qvel[ids.cv:ids.cv + 6] = 0
    mujoco.mj_forward(m, d)


def rel(d, ids):
    """フライパン座標での円板の中心と、円板の表の向き（法線の一致。-1 で裏返り）。"""
    R = d.xmat[ids.pan].reshape(3, 3)
    return R.T @ (d.xpos[ids.cake] - d.xpos[ids.pan]), float(R[:, 2] @ d.xmat[ids.cake].reshape(3, 3)[:, 2])


def level_wrist(m, ids, q):
    """肩・肘が与えられたとき、フライパンが水平になる手首の角度を数値で求める。"""
    d = mujoco.MjData(m)
    best = None
    for w in np.linspace(*ids.rng[3], 400):
        d.qpos[ids.q] = q
        d.qpos[ids.q[3]] = w
        mujoco.mj_kinematics(m, d)
        R = d.xmat[ids.pan].reshape(3, 3)
        if best is None or R[2, 2] > best[0]:
            best = (R[2, 2], w)
    return best[1], best[0]
