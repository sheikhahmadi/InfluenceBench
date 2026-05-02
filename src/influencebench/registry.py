from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
from influencebench.methods import classical


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    family: str
    runner: Optional[Callable] = None
    precomputed: bool = False


REGISTRY = {
    "dc": MethodSpec("dc", "local", classical.run_dc),
    "h": MethodSpec("h", "local", classical.run_h),
    "nd": MethodSpec("nd", "semi_local", classical.run_nd),
    "slc": MethodSpec("slc", "semi_local", classical.run_slc),
    "laspn": MethodSpec("laspn", "semi_local", classical.run_laspn),
    "bc": MethodSpec("bc", "global", classical.run_bc),
    "cc": MethodSpec("cc", "global", classical.run_cc),
    "pr": MethodSpec("pr", "global", classical.run_pr),
    "ks": MethodSpec("ks", "core", classical.run_ks),
    "csrm": MethodSpec("csrm", "core", classical.run_csrm),
    "cagm": MethodSpec("cagm", "gravity", classical.run_cagm),
    "dkbc": MethodSpec("dkbc", "gravity", classical.run_dkbc),
    "glc": MethodSpec("glc", "hybrid", classical.run_glc),
    "mv": MethodSpec("mv", "community", classical.run_mv),
    "mdc": MethodSpec("mdc", "multi_perspective", classical.run_mdc),
    "eml": MethodSpec("eml", "learning", precomputed=True),
    "agnn": MethodSpec("agnn", "learning", precomputed=True),
    "mrcnn": MethodSpec("mrcnn", "learning", precomputed=True),
    "cnini": MethodSpec("cnini", "learning", precomputed=True),
}


def get_method(method_id: str) -> MethodSpec:
    if method_id not in REGISTRY:
        raise KeyError(f"Unknown method: {method_id}")
    return REGISTRY[method_id]
