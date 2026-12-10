"""Make the in-tree ``iqpgibbs`` package importable without installation."""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
