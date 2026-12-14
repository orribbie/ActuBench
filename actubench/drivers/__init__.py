"""Motor drivers. `load_driver("robstride")`, `load_driver("simulated")` or `load_driver("my_driver.py")`."""

import importlib
import importlib.util
import os

from .base import Driver, State

__all__ = ["Driver", "State", "load_driver"]


def load_driver(spec: str, args: dict | None = None) -> Driver:
    if spec.endswith(".py"):
        from ..config import WORKSPACE
        found = [p for p in (spec, os.path.join(WORKSPACE, spec)) if os.path.exists(p)]
        if not found:
            raise SystemExit(f"no such driver file: {spec}")
        spec = found[0]
        s = importlib.util.spec_from_file_location("user_driver", spec)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
    else:
        try:
            mod = importlib.import_module(f"actubench.drivers.{spec}")
        except ModuleNotFoundError as e:
            if e.name != f"actubench.drivers.{spec}":
                raise
            raise SystemExit(f"unknown driver '{spec}': use robstride, simulated, or a path to a .py file")
    return mod.Driver(**(args or {}))
