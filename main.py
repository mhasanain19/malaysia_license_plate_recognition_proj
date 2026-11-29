"""Launch the GUI."""
import os
import signal
import sys
import traceback

import cv2  # type: ignore

from GUI import run_gui


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.SIG_IGN)

    project_root = os.path.dirname(os.path.abspath(__file__))
    project_venv = os.path.join(project_root, ".venv")
    running_prefix = os.path.abspath(sys.prefix)

    if not running_prefix.startswith(os.path.abspath(project_venv)):
        print("WARNING: You are not using this project's Python environment.")
        print(f"Running Python: {sys.executable}")
        print(f"Project Python: {os.path.join(project_venv, 'Scripts', 'python.exe')}")
        print("Use this command:")
        print(r".\.venv\Scripts\python.exe -u main.py")

    try:
        run_gui()
    except Exception as e:
        cv2.destroyAllWindows()
        print(f"\nError: {e}")
        traceback.print_exc()
