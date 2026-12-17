"""PICO GridWorld, exactly compatible with SONAPSE-PICO `env.py` (Kai Piper, MIT, commit fce93a2), plus ASCENT
extensions that are OFF by default:

* `noise` (original): independent Bernoulli flips of the 50 map bits, drawn from the layout RNG exactly as the
  original simulator does (needed to reproduce historical numbers bit-for-bit).
* `corruption`: an ASCENT corruption model (see `corruption.py`) applied to the clean 50 map bits using a separate
  RNG stream seeded from (seed, 7919), so the layout and dynamics never depend on the corruption.
* `dynamic`: Family C. At step `t`, `k` wall cells open and `k` free cells close (resources stay reachable).
* size / n_res / wall_p / max_steps variants are those of the original evaluation (big15, dense walls).

Observations are 55 floats: wall 5x5, resource 5x5 (egocentric, row-major), one-hot last action (4), pickup bit.
"""
from __future__ import annotations

import hashlib
from collections import deque

import numpy as np

ACTIONS = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
N_ACT = 4
TRAIN0, VAL0, TEST0 = 0, 1_000_000, 2_000_000
OBS_DIM = 55


def obs_dim(view=2):
    w = 2 * view + 1
    return 2 * w * w + N_ACT + 1


def bfs_dist(walls, start):
    d = -np.ones(walls.shape, int)
    d[start] = 0
    q = deque([start])
    while q:
        y, x = q.popleft()
        for dy, dx in ACTIONS:
            n = (y + dy, x + dx)
            if 0 <= n[0] < walls.shape[0] and 0 <= n[1] < walls.shape[1] and not walls[n] and d[n] < 0:
                d[n] = d[y, x] + 1
                q.append(n)
    return d


class GridWorld:
    def __init__(self, seed, size=13, n_res=5, wall_p=0.18, max_steps=60, view=2, noise=0.0,
                 corruption=None, dynamic=None):
        self.seed = seed
        self.size, self.n_res, self.wall_p = size, n_res, wall_p
        self.max_steps, self.view, self.noise = max_steps, view, noise
        self.rng = np.random.default_rng(seed)
        self._gen()
        self.corruption = corruption
        self.crng = np.random.default_rng([int(seed), 7919])
        if corruption is not None:
            corruption.reset(self.crng)
        self.dynamic = dynamic
        self.changed_cells = []

    def _gen(self):
        s = self.size
        while True:
            w = (self.rng.random((s, s)) < self.wall_p)
            w[0, :] = w[-1, :] = w[:, 0] = w[:, -1] = True
            free = np.argwhere(~w)
            if len(free) < self.n_res + 5:
                continue
            idx = self.rng.choice(len(free), self.n_res + 1, replace=False)
            pos = tuple(int(v) for v in free[idx[0]])
            res = {tuple(int(v) for v in free[i]) for i in idx[1:]}
            reach = bfs_dist(w, pos)
            if all(reach[r] >= 0 for r in res):
                break
        self.walls, self.pos, self.res = w, pos, res
        self.t, self.last_a, self.got = 0, -1, 0.0
        self.collected = 0
        self.start = pos
        self.res0 = frozenset(res)

    def fingerprint(self) -> str:
        """Layout identity: wall grid + start + initial resources. Equal fingerprints = equivalent maps."""
        h = hashlib.sha256()
        h.update(np.packbits(self.walls).tobytes())
        h.update(repr((self.size, self.start, sorted(self.res0))).encode())
        return h.hexdigest()[:16]

    def clean_map(self):
        v, s = self.view, self.size
        W = 2 * v + 1
        y0, x0 = self.pos[0] - v, self.pos[1] - v
        o = np.zeros((2, W, W), np.float32)
        o[0] = 1.0
        ys, xs = max(0, y0), max(0, x0)
        ye, xe = min(s, y0 + W), min(s, x0 + W)
        o[0, ys - y0:ye - y0, xs - x0:xe - x0] = self.walls[ys:ye, xs:xe]
        for (ry, rx) in self.res:
            i, j = ry - y0, rx - x0
            if 0 <= i < W and 0 <= j < W:
                o[1, i, j] = 1.0
        return o

    def obs(self):
        o = self.clean_map()
        if self.noise > 0:
            flip = self.rng.random(o.shape) < self.noise
            o = np.where(flip, 1 - o, o).astype(np.float32)
        if self.corruption is not None:
            o = self.corruption.apply(o, self).astype(np.float32)
        la = np.zeros(N_ACT + 1, np.float32)
        if self.last_a >= 0:
            la[self.last_a] = 1
        la[-1] = self.got
        return np.concatenate([o.ravel(), la])

    def _apply_dynamic(self):
        d = self.dynamic
        rng = np.random.default_rng([int(self.seed), 104729])
        s = self.size
        for _ in range(50):
            w = self.walls.copy()
            interior_walls = [tuple(c) for c in np.argwhere(w[1:-1, 1:-1]) + 1]
            free = [tuple(c) for c in np.argwhere(~w) if tuple(c) != self.pos and tuple(c) not in self.res]
            if len(interior_walls) < d["k"] or len(free) < d["k"]:
                return
            op = [interior_walls[i] for i in rng.choice(len(interior_walls), d["k"], replace=False)]
            cl = [free[i] for i in rng.choice(len(free), d["k"], replace=False)]
            for c in op:
                w[c] = False
            for c in cl:
                w[c] = True
            reach = bfs_dist(w, self.pos)
            if all(reach[r] >= 0 for r in self.res):
                self.walls = w
                self.changed_cells = op + cl
                return

    def step(self, a):
        dy, dx = ACTIONS[a]
        ny, nx = self.pos[0] + dy, self.pos[1] + dx
        if not self.walls[ny, nx]:
            self.pos = (ny, nx)
        self.got = 0.0
        if self.pos in self.res:
            self.res.discard(self.pos)
            self.got = 1.0
            self.collected += 1
        self.t += 1
        self.last_a = a
        if self.dynamic is not None and self.t == self.dynamic["t"]:
            self._apply_dynamic()
        return self.done

    @property
    def success(self):
        return len(self.res) == 0

    @property
    def done(self):
        return self.success or self.t >= self.max_steps


# Named environment variants (Family A / C). All keep the 55-d observation and 4 actions.
VARIANTS = {
    "default": {},
    "big15": {"size": 15, "n_res": 6, "max_steps": 90},
    "dense": {"wall_p": 0.28},
    "sparse_res": {"n_res": 3, "max_steps": 60},
    "big17": {"size": 17, "n_res": 6, "max_steps": 120},
    "dynamic": {"dynamic": {"t": 15, "k": 3}},
}
