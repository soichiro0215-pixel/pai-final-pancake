"""手応え → 跳ねやすさ（接触の減衰比）。3 回の跳ねをそろえて平均し、主成分 25 個 → ガウス核の回帰。"""
import numpy as np
from .motion import HOPS, PERIOD, HEAD

LINE = 0.5                                # これ以上なら「跳ねにくい」


def noisy(E, sigma, rng, every=1):
    """トルクの読み：雑音 sigma [N·m]、every ms ごとに読み出して間は保つ。"""
    R = E + rng.normal(0, sigma, E.shape)
    return R if every == 1 else np.repeat(R[:, ::every], every, axis=1)[:, :E.shape[1]]


def features(E):
    n = len(E); h = E[:, HEAD:HEAD + HOPS * PERIOD].reshape(n, HOPS, PERIOD, 3)
    return np.hstack([h.mean(1)[:, 50:210].reshape(n, 40, 4, 3).mean(2).reshape(n, -1), h.std(1)[:, 50:210].reshape(n, 10, 16, 3).mean(2).reshape(n, -1)])


class Reader:
    def fit(self, E, y):
        F = features(E); self.m, self.s = F.mean(0), F.std(0) + 1e-9
        self.V = np.linalg.svd((F - self.m) / self.s, full_matrices=False)[2][:25].T
        P = (F - self.m) / self.s @ self.V; self.sp = P.std(0); self.P = P / self.sp; self.y0 = y.mean(); fold = np.arange(len(y)) % 5; best = None
        D2 = ((self.P[:, None] - self.P[None]) ** 2).sum(-1)
        for g in (15, 40, 120):
            K = np.exp(-D2 / 2 / g)
            for l in (.03, .1, .3, 1.):
                e = 0.
                for k in range(5):
                    a, b = fold != k, fold == k
                    e += ((K[np.ix_(b, a)] @ np.linalg.solve(K[np.ix_(a, a)] + l * np.eye(a.sum()), y[a] - self.y0) + self.y0 - y[b]) ** 2).sum()
                if best is None or e < best[0]: best = (e, g, l)
        _, self.g, l = best; self.w = np.linalg.solve(np.exp(-D2 / 2 / self.g) + l * np.eye(len(y)), y - self.y0)
        return self

    def __call__(self, E):
        P = (features(E) - self.m) / self.s @ self.V / self.sp
        return np.exp(-((P[:, None] - self.P[None]) ** 2).sum(-1) / 2 / self.g) @ self.w + self.y0

    def save(self, f): np.savez_compressed(f, **{k: getattr(self, k) for k in ("m", "s", "V", "sp", "P", "w", "g", "y0")})

    @classmethod
    def load(cls, f):
        r, z = cls(), np.load(f)
        for k in z.files: setattr(r, k, z[k])
        return r
