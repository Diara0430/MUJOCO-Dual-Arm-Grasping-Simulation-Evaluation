#!/usr/bin/env python3
"""Backwards-compatible entry point (Scheme B, interactive viewer).

The 1400-line monolith now lives in `bimanual_grasp/` (see bimanual_grasp/__init__.py); the original
script is kept unchanged as legacy/batch_grasp_pair_eval_schemeB_v1.py for reference.

    python batch_grasp_pair_eval_schemeB.py                 # viewer, all scenes, AABB sampling
    python batch_grasp_pair_eval_schemeB.py --headless      # any run_eval.py flag works here
"""
import sys

from bimanual_grasp.runner import main

if __name__ == "__main__":
    main(sys.argv[1:])
