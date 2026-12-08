"""Build the single-file EXE with PyInstaller.

Run on Windows to get a Windows .exe (PyInstaller cannot cross-compile):
    python build.py
Result: dist/CO2Dashboard.exe
"""
import os

import PyInstaller.__main__

SEP = os.pathsep  # ';' on Windows, ':' on macOS/Linux

PyInstaller.__main__.run([
    "app.py",
    "--name=CO2Dashboard",
    "--onefile",          # one .exe file, as the assignment requires
    "--noconfirm",        # overwrite the previous build without asking
    "--clean",
    # Our own files that must be inside the EXE
    f"--add-data=data{SEP}data",
    f"--add-data=assets{SEP}assets",
    # Dash and Plotly ship JavaScript/JSON files that PyInstaller does not find on its own
    "--collect-data=dash",
    "--collect-data=plotly",
    "--collect-submodules=dash",
    # Keep the console window: it shows the URL and errors, and closing it stops the server.
])
