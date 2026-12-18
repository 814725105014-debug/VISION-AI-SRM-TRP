"""VISION AI: live camera ingest, plate locking, entry log and dashboard on top of fast-alpr."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("vision-ai")  # the version in pyproject.toml, as installed
except PackageNotFoundError:  # running from a source folder that was never installed
    __version__ = "0.0.0"
