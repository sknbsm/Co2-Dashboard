"""Entry point: starts the dashboard and opens it in the default browser.

Run from source:   python app.py
Build the EXE:     python build.py
"""
import socket
import threading
import webbrowser

from dashboard import create_app

HOST = "127.0.0.1"
PREFERRED_PORT = 8050


def free_port(preferred: int) -> int:
    """Use the preferred port, or any free one if it is taken (e.g. EXE started twice)."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((HOST, port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise RuntimeError("No free port found")


def main() -> None:
    port = free_port(PREFERRED_PORT)
    url = f"http://{HOST}:{port}/"
    app = create_app()

    print(f"Dashboard running at {url}")
    print("Close this window to stop the dashboard.")
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()

    # debug must stay False: the debug reloader restarts the process, which breaks in an EXE.
    app.run(host=HOST, port=port, debug=False)


if __name__ == "__main__":
    main()
