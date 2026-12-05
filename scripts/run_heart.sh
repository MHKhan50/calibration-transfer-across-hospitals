#!/bin/bash
# Leave-one-hospital-out recalibration study on the UCI Heart Disease data. A few minutes on a laptop.
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q numpy pandas scikit-learn scipy pytest 2>/dev/null || true
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -W ignore -m calibench.cli --out results --draws 200
