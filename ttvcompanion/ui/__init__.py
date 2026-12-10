"""Local web UI (`ttvcompanion ui`): FastAPI server plus static front end. Needs the [ui] extra.

Thin layer: the server calls the same library functions as the CLI; no science
code lives here. `analysis.py` turns results into JSON payloads (pure functions).
"""
