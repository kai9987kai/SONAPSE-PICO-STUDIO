"""Minimal Python binding to a locally compiled studio_pico library."""
import ctypes as c
from pathlib import Path
import sys


class Session:
    def __init__(self, library):
        self.lib = lib = c.CDLL(str(Path(library).resolve()))
        floats = c.POINTER(c.c_float)
        lib.studio_input.argtypes = lib.studio_output.argtypes = []
        lib.studio_create.argtypes = []
        lib.studio_create.restype = c.c_void_p
        lib.studio_destroy.argtypes = lib.studio_reset.argtypes = [c.c_void_p]
        lib.studio_destroy.restype = lib.studio_reset.restype = None
        lib.studio_step.argtypes = [c.c_void_p, floats, c.c_int, floats, c.c_int]
        self.n = lib.studio_input()
        self.m = lib.studio_output()
        self.output = (c.c_float * self.m)()
        self.ptr = lib.studio_create()
        if not self.ptr:
            raise RuntimeError("Unable to load embedded model")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.ptr:
            self.lib.studio_destroy(self.ptr)
            self.ptr = None

    def reset(self):
        if not self.ptr:
            raise RuntimeError("Session closed")
        self.lib.studio_reset(self.ptr)

    def step(self, observation):
        if not self.ptr:
            raise RuntimeError("Session closed")
        if len(observation) != self.n:
            raise ValueError(f"Expected {self.n} inputs")
        inputs = (c.c_float * self.n)(*observation)
        action = self.lib.studio_step(self.ptr, inputs, self.n, self.output, self.m)
        if action < 0:
            raise RuntimeError(f"Inference failed ({action})")
        return action, list(self.output)


if __name__ == "__main__":
    with Session(sys.argv[1]) as session:
        for t in (0, 1):
            a, logits = session.step([t] * session.n)
            print(a, *logits)
        session.reset()
        try:
            session.step([float("nan")] * session.n)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Non-finite input accepted")
