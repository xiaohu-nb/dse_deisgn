from __future__ import annotations

import itertools
import math

from .common import stable_hash
from .specs import SCHEMA_VERSION, validate_design_space_spec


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
        self.variable_ids = ["pe_mesh", "scratchpad_kb", "accumulator_kb"]
        self.constraints = ([] if self.memory_limit is None else [{"id": "total_memory_kb",
                             "kind": "sum_lte", "variables": ["scratchpad_kb", "accumulator_kb"],
                             "limit": self.memory_limit, "unit": "KiB"}])
        spec = {"schema_version": SCHEMA_VERSION, "space_id": "gemmini_arch.v1",
                "variables": [{"id": key, "type": "integer", "domain": axis,
                               "unit": unit} for key, axis, unit in zip(
                                   self.variable_ids, self.axes, ["PE_per_dimension", "KiB", "KiB"])],
                "constraints": self.constraints, "candidate_format": "named_values.v1"}
        spec["fingerprint"] = stable_hash(spec)
        self.specification = validate_design_space_spec(spec)
        self.fingerprint = spec["fingerprint"]

    def valid(self, candidate):
        if isinstance(candidate, dict):
            if set(candidate) != set(self.variable_ids):
                return False
            candidate = tuple(candidate[key] for key in self.variable_ids)
        if not isinstance(candidate, (tuple, list)):
            return False
        return (len(candidate) == 3 and all(x in axis for x, axis in zip(candidate, self.axes))
                and (self.memory_limit is None or candidate[1] + candidate[2] <= self.memory_limit))

    def candidate_to_dict(self, candidate):
        if isinstance(candidate, dict):
            if not self.valid(candidate):
                raise ValueError("candidate is outside this design space")
            return {key: candidate[key] for key in self.variable_ids}
        if not self.valid(candidate):
            raise ValueError("candidate is outside this design space")
        return dict(zip(self.variable_ids, candidate))

    def candidate_from_dict(self, candidate):
        if not self.valid(candidate):
            raise ValueError("candidate is outside this design space")
        return tuple(candidate[key] for key in self.variable_ids)

    def to_spec(self):
        return self.specification

    def encode(self, x):
        return [math.log2(v) / max(math.log2(max(axis)), 1) for v, axis in zip(x, self.axes)]
