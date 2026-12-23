"""Sphinx configuration."""

from importlib.metadata import version as package_version

project = "shipcast"
release = package_version("shipcast")

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]
exclude_patterns = ["_build"]

napoleon_google_docstring = True
napoleon_numpy_docstring = False
# Render "Attributes" as fields; otherwise dataclass fields are documented twice.
napoleon_use_ivar = True
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# Skip undocumented parameters; dataclass fields are already listed as attributes.
autodoc_typehints_description_target = "documented"

html_theme = "sphinx_rtd_theme"
html_show_copyright = False
