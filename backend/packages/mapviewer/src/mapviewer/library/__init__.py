"""The tools themselves, one module for each category of the catalogue.

Importing a module adds its tools to :data:`mapviewer.tools`.
"""

from __future__ import annotations

import importlib
import pkgutil


def load() -> None:
    """Add all tools to :data:`mapviewer.tools`. Can be called repeatedly."""
    for module in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{module.name}")
