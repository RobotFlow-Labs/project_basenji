"""Test configuration — force CPU backend before any imports."""

import os

# Force CPU backend for all tests to avoid CUDA OOM in test environments.
# Must be set before anima_basenji.api is imported (reads env at import time).
os.environ.setdefault("ANIMA_BACKEND", "cpu")
