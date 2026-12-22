"""Sphinx configuration for the Map Viewer backend API docs."""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND_DIR))

# Import the whole app before autodoc runs. Once autodoc has documented a Pydantic
# model, creating further models (such as rio-tiler's) fails.
import app.main  # noqa: E402, F401
from app import __version__  # noqa: E402

project = "Map Viewer Backend"
author = "Mihovil Rak"
copyright = "2025-2026, Mihovil Rak"
release = __version__
version = ".".join(__version__.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_autodoc_typehints",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
templates_path = ["_templates"]
exclude_patterns = ["build"]

# -- autodoc / napoleon -----------------------------------------------------
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_ivar = True  # avoid duplicating "Attributes:" with autodoc members
typehints_fully_qualified = False
always_document_param_types = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

# -- MyST ---------------------------------------------------------------------
myst_heading_anchors = 3
suppress_warnings = [
    "myst.xref_missing",
    # Third-party (starlette) forward refs that cannot be resolved.
    "sphinx_autodoc_typehints.forward_reference",
]

# -- HTML ---------------------------------------------------------------------
html_theme = "sphinx_rtd_theme"
html_static_path: list[str] = []
html_theme_options = {"prev_next_buttons_location": "bottom"}
