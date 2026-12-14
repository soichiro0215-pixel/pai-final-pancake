import numpy as np
from pancake import evaluate as ev
from pancake.motion import flip, knots, probe, probe_plan
from pancake.rig import Rig
from pancake.scene import STALL


def rig():
    r = Rig(); return r, probe_plan(r, knots(ev.SW["fixed"])[0][0])


def test_scenes_are_fixed_by_seed():
    a, b = ev.scenes(7, 5), ev.scenes(7, 5)
    assert all(np.allclose(x["xy"], y["xy"]) and x["mass"] == y["mass"] for x, y in zip(a, b))
    assert all(.02 <= s["mass"] <= .08 and .2 <= s["mu"] <= .8 and .2 <= s["damp"] <= .8 for s in ev.scenes(8, 200))


def test_probe_keeps_the_disc_and_respects_the_servo():
    r, plan = rig(); top = []; r.on_step = lambda x: top.append(np.abs(x.d.ctrl).max())
    for i, s in enumerate(ev.scenes(11, 3)):
        r.reset(s, plan[0][0], i); ok, E = probe(r, plan); assert ok and E.shape[1] == 3
    assert max(top) <= STALL + 1e-9


def test_same_seed_gives_the_same_result():
    out = []
    for _ in range(2):
        r, _p = rig(); s = ev.scenes(12, 1)[0]; r.reset(s, knots(ev.SW["fixed2"])[0][0], 3); flip(r, ev.SW["fixed2"], 1); out.append(r.d.qpos.copy())
    assert np.array_equal(*out)


def test_learned_swing_beats_the_formula():
    r, _p = rig(); n = dict(fixed2=0, formula=0)
    for i, s in enumerate(ev.scenes(13, 20)):
        for k in n: r.reset(s, knots(ev.SW[k])[0][0], i); n[k] += flip(r, ev.SW[k], 1)
    assert n["fixed2"] > n["formula"]


def test_settling_moves_a_slippery_disc_to_the_rim():
    from pancake.settle import EdgeRig, settle
    from pancake.scene import rel
    r = EdgeRig("spheres"); s = dict(ev.scenes(14, 1)[0], mu=.22, xy=np.zeros(2)); r.reset(s, knots(ev.SW["fixed2"])[0][0], 0)
    assert settle(r) and r.seated(1) and rel(r.d, r.ids)[0][0] > .015
