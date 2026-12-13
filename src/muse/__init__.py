"""Muse serves multimodal models on demand through one HTTP gateway.

Read `/llms.txt` for an overview, `/v1/capabilities` for live model and
route metadata, and `/openapi.json` for request schemas. In Python,
`muse.core.discovery.modality_discovery()` reads the installed route
declarations without importing inference backends.

The Python package and command are named `muse`. Distribution metadata
and the installed version come from `museq`.
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("museq")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
