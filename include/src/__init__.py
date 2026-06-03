"""GreenVision - EfficientNet-B0 plant-disease classifier (training pipeline).

The package is importable as ``greenvision`` after ``pip install -e .`` (see
pyproject.toml, which maps the package root to ``include/src``). Submodules are
imported explicitly by callers - nothing heavy is imported here so that
``python -m greenvision.train`` and ``greenvision.serve`` start fast.
"""

__version__ = "0.1.0"
