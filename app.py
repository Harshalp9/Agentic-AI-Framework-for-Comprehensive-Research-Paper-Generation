"""Backward-compatible Streamlit launcher.

Use ``streamlit run app.py``. The UI script is executed on each Streamlit
rerun; importing it as a module would leave it cached after the first render.
"""

from pathlib import Path
import runpy


runpy.run_path(str(Path(__file__).resolve().parent / "ui" / "streamlit_app.py"))
