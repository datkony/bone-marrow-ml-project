"""Gói EDA: import mọi module con để các lớp @register tự đăng ký vào REGISTRY."""

from importlib import import_module
from pkgutil import iter_modules

from .base import REGISTRY, EDAContext, EDAResult, EDAStep, register, save_result

for _m in iter_modules(__path__):
    if _m.name != "base":
        import_module(f"{__name__}.{_m.name}")

__all__ = ["REGISTRY", "EDAContext", "EDAResult", "EDAStep", "register", "save_result"]
