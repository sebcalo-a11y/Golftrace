import logging
import os
import socket
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import uvicorn
import webview

from server import app


def main():
    if sys.platform == "darwin":
        log_path = Path.home() / "Library" / "Logs" / "Fairway" / "desktop.log"
    elif os.name == "nt":
        log_path = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "Fairway" / "Logs" / "desktop.log"
    else:
        log_path = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state")) / "fairway" / "desktop.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8"):
            pass
    except OSError:
        log_path = Path(tempfile.gettempdir()) / "fairway-desktop.log"
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    port = listener.getsockname()[1]

    api = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
    thread = threading.Thread(target=api.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as response:
                if response.status == 200:
                    break
        except Exception:
            time.sleep(0.25)
    else:
        raise RuntimeError("Fairway could not start its local tracking engine.")

    try:
        window = webview.create_window(
            "Fairway — Ball Flight Studio",
            url,
            width=1440,
            height=960,
            min_size=(900, 650),
        )
        webview.start(debug=False)
    finally:
        api.should_exit = True
        thread.join(timeout=3)
        listener.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("Fairway desktop app stopped unexpectedly")
        raise
