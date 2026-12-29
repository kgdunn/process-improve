# Configuration file for the Sphinx documentation builder.

import sys
import tomllib
from pathlib import Path

# Add the src/ directory to the path so autodoc can find the package (ENG-14).
_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "src"))
# ...and _ext/, the docs' own extensions.
sys.path.insert(0, str(_repo_root / "docs" / "_ext"))

# -- Project information -----------------------------------------------------

_pyproject = tomllib.loads(_repo_root.joinpath("pyproject.toml").read_text(encoding="utf-8"))
release = _pyproject["project"]["version"]

project = "process-improve"
# Sphinx fills in %Y with the year of the build.
copyright = "2010-%Y, Kevin Dunn"  # noqa: A001
author = "Kevin Dunn"

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "nbsphinx",
    "page_description",  # _ext/: each page's own description in its link preview
    "questionnaire",  # _ext/: the security questionnaire, one CSV file, as questions and answers
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**/.ipynb_checkpoints"]

# -- nbsphinx settings ------------------------------------------------------
# Notebooks under user_guide/case_studies/ are committed without outputs (the
# ``nbstripout`` pre-commit hook strips them). nbsphinx executes them at docs
# build time; live datasets are fetched from https://openmv.net/.
nbsphinx_execute = "auto"
nbsphinx_allow_errors = False
nbsphinx_timeout = 300

# -- Napoleon settings (NumPy docstrings) ------------------------------------

napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_include_init_with_doc = True
napoleon_use_param = True
napoleon_use_rtype = True

# -- Autodoc settings -------------------------------------------------------

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
}

# `process_improve.mcp_server` imports `mcp` at module import time, and autodoc imports a
# module with ``try_reload=True``. `mcp_types` does not survive a reload: rebuilding its
# pydantic models raises ``PydanticSchemaGenerationError: The type annotation for
# `__pydantic_extra__` must be `dict[str, ...]```. The module itself imports perfectly
# well in an ordinary interpreter, so this is autodoc's reload, not a broken dependency.
# Mocking the third-party package lets `mcp_server`'s own docstrings be documented; only
# names reached through `mcp` render as mocks.
autodoc_mock_imports = ["mcp"]

# -- Intersphinx mapping ----------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "sklearn": ("https://scikit-learn.org/stable/", None),
}

# -- Nitpick ignore ---------------------------------------------------------
# Suppress cross-reference warnings from inherited sklearn docstrings that
# reference labels/terms defined only inside sklearn's own documentation.
nitpick_ignore = [
    ("std:term", "meta-estimator"),
    ("std:label", "metadata_routing"),
]

# -- HTML output -------------------------------------------------------------

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]

# The short title keeps the navbar to one line on a phone; the default,
# "process-improve <version> documentation", was cut off.
html_title = "process-improve"
html_favicon = "_static/logo/favicon.png"

# The docs' address. Sphinx uses it for each page's canonical link, and
# _templates/layout.html for the absolute addresses that link previews need.
html_baseurl = "https://kgdunn.github.io/process-improve/"

# What a shared link to any page shows (Open Graph tags in _templates/layout.html).
html_context = {
    "social_description": (
        "process-improve: designed experiments, multivariate models (PCA, PLS) and process "
        "monitoring in Python, from the free textbook Process Improvement using Data."
    ),
    "social_image": html_baseurl + "_static/readme/social-preview.png",
    "social_image_alt": "process-improve: designed experiments, multivariate models and process monitoring in Python.",
}

html_theme_options = {
    # The mark is a two-level factorial design in two factors with a center point, in the
    # README banner's colors.
    "logo": {
        "text": "process-improve",
        "image_light": "_static/logo/logo-light.svg",
        "image_dark": "_static/logo/logo-dark.svg",
        "alt_text": "process-improve: home",
    },
    "github_url": "https://github.com/kgdunn/process-improve",
    "icon_links": [
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/process-improve/",
            "icon": "fa-brands fa-python",
        },
        {
            "name": "The textbook: Process Improvement using Data",
            "url": "https://learnche.org/pid",
            "icon": "fa-solid fa-book-open",
        },
    ],
    "navbar_align": "left",
    "header_links_before_dropdown": 5,
    "show_toc_level": 2,
    "navigation_with_keys": True,
    "pygments_light_style": "default",
    "pygments_dark_style": "monokai",
    # The landing page uses the full width: no page outline beside it.
    "secondary_sidebar_items": {"**": ["page-toc", "sourcelink"], "index": []},
}

# ...and no section navigation on its left either.
html_sidebars = {"index": []}
