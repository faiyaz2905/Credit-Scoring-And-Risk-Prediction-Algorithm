"""Production entry point for the CreditScope Flask app.

Render can start this app with: gunicorn app:app
"""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
DEMO_DIR = ROOT_DIR / "demo"

if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))

from demo.app import app  # noqa: E402,F401
