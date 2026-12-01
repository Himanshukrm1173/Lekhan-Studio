"""Streamlit Community Cloud entry point for Lekhan Studio."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from annotator.streamlit_app import main

main(hosted=True)
