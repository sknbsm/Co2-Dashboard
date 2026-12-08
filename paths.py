"""Find bundled files both when running from source and inside the PyInstaller EXE.

A one-file EXE unpacks itself into a temporary folder at startup and stores that
folder in sys._MEIPASS. Relative paths like "data/x.csv" would point to wherever
the user double-clicked the EXE, so always build paths with resource_path().
"""
import os
import sys

BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


def resource_path(*parts: str) -> str:
    return os.path.join(BASE_DIR, *parts)
