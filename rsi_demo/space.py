from __future__ import annotations

import itertools
import math


class DesignSpace:
    def __init__(self, config):
        self.axes = [list(config["space"][key]) for key in ("pe", "scratchpad_kb", "accumulator_kb")]
        self.memory_limit = config.get("constraints", {}).get("max_total_memory_kb")
        supported = {"max_total_memory_kb"}
        if set(config.get("constraints", {})) - supported:
            raise ValueError("unsupported constraints")
        if any(not axis or any(not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in axis) for axis in self.axes):
            raise ValueError("space axes must contain positive integers")
        self.candidates = [tuple(x) for x in itertools.product(*self.axes) if self.valid(x)]
        if not self.candidates:
            raise ValueError("empty feasible design space")

    def valid(self, candidate):
        return (len(candidate) == 3 and all(x in axis for x, axis in zip(candidate, self.axes))
                and (self.memory_limit is None or candidate[1] + candidate[2] <= self.memory_limit))

    def encode(self, x):
        return [math.log2(v) / max(math.log2(max(axis)), 1) for v, axis in zip(x, self.axes)]
