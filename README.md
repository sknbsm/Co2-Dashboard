# CO2 emissions and climate vulnerability – Dashboard

Visual Data Science, Assignment 2 · Serkan Besim, Mark Hanyvari

Interactive Dash dashboard, delivered as a single Windows EXE built with PyInstaller.

## Project layout

```
app.py              entry point: starts the server and opens the browser
dashboard.py        layout, charts and callbacks  (most of the work happens here)
paths.py            resource_path(): finds files inside the EXE
build.py            builds dist/CO2Dashboard.exe
data/               cleaned CSVs used by the dashboard (bundled into the EXE)
assets/             CSS, images, map outlines (bundled into the EXE)
scripts/            one-off helper scripts (data prep, map download)
```

## Setup (Windows, once)

1. Install Python 3.12 or 3.13 from python.org (tick "Add python.exe to PATH").
   Avoid the Microsoft Store version.
2. In the project folder:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   (macOS/Linux: `source .venv/bin/activate`)

## Run from source

```
python app.py
```
The browser opens at http://127.0.0.1:8050. Stop with Ctrl+C.

## Build the EXE (Windows only)

```
.venv\Scripts\activate
python build.py
```
Result: `dist\CO2Dashboard.exe` (about 60–80 MB). Takes 1–2 minutes.

Always build from the clean `.venv`. Building with a global Python that has
lots of packages installed makes the EXE bigger and can make it crash on start.

## Rules for everyone writing code

- Load files only through `resource_path("data", "file.csv")`, never with a
  plain relative path, or the EXE will not find them.
- New data files go in `data/`, images/CSS in `assets/`. Both are bundled automatically.
- Keep `debug=False` in `app.py`.
- Pass `config=GRAPH_CONFIG` to every `dcc.Graph` so maps work offline.
- New Python package? Add it to `requirements.txt`.

## Before submitting

- [ ] Build on Windows, copy the EXE to another folder (e.g. Desktop) and run it
- [ ] Turn Wi-Fi off and check that every chart still loads (especially the map)
- [ ] Test on a second computer without Python installed
- [ ] Check it fits one screen at 1920×1080
