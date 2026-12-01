# conftest.py — pytest root configuration
# Ensures project root is on sys.path for all tests.

import sys
from pathlib import Path

# Insert project root so `from src.xxx import ...` works in all test files
sys.path.insert(0, str(Path(__file__).resolve().parent))
