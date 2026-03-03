"""
Pytest configuration. Paths are defined in test_agent_e2e.py; this file is for any shared fixtures.
"""
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "fixtures"
KB_DIR = ROOT / "KB"
