"""Start the engine and open the window.  python -m splitanything [--browser] [--port N]"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time


class Bridge:
    """Functions the page may call in the desktop window."""

    def __init__(self):
        self._window = None

    def choose_folder(self):
        import webview
        kind = getattr(getattr(webview, "FileDialog", None), "FOLDER", None) or webview.FOLDER_DIALOG
        picked = self._window.create_file_dialog(kind)
        return picked[0] if picked else None


def _port(wanted: int) -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", wanted))
        return s.getsockname()[1]


def _only_instance():
    """Hold a lock for the life of the process. None if another copy already has it."""
    from .paths import data_dir
    f = open(data_dir() / "running.lock", "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


def _dark_title_bar(window):
    """Windows: paint the caption the same colour as the page."""
    try:
        import ctypes
        hwnd = window.native.Handle.ToInt64()
        for attribute, value in ((20, 1), (35, 0x0F0605), (36, 0xFFFFFF)):     # dark mode, caption, text (BGR)
            v = ctypes.c_int(value)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(hwnd), attribute, ctypes.byref(v), 4)
    except Exception:
        pass                                    # cosmetic only (Windows 10 lacks caption colours)


def main():
    ap = argparse.ArgumentParser(prog="splitanything")
    ap.add_argument("--browser", action="store_true", help="open in the browser instead of a window")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-open", action="store_true", help="only start the server")
    args = ap.parse_args()
    # pythonw has no console; give prints and tracebacks somewhere to go
    if sys.stdout is None or sys.stderr is None:
        from .paths import data_dir
        log = open(data_dir() / "log.txt", "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    import uvicorn
    from . import server
    lock = _only_instance()
    if lock:                                    # a second copy must not sweep away the first one's work
        server.clean_temp()
    port = _port(args.port)
    url = f"http://127.0.0.1:{port}/?key={server.KEY}"
    srv = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    while not srv.started and thread.is_alive():
        time.sleep(0.02)
    threading.Thread(target=server._gpu_name, daemon=True).start()    # warm the slow torch import
    if args.no_open or args.browser:
        print(url, flush=True)
        if args.browser:
            import webbrowser
            webbrowser.open(url)
        try:
            thread.join()
        except KeyboardInterrupt:
            srv.should_exit = True
        return
    import webview
    from .paths import web_dir
    if os.name == "nt":                         # own taskbar button instead of Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SplitAnything.App")
    bridge = Bridge()
    bridge._window = webview.create_window("SplitAnything", url, js_api=bridge, width=1240, height=860,
                                           min_size=(760, 620), background_color="#05060f")
    bridge._window.events.before_show += lambda: _dark_title_bar(bridge._window)
    webview.start(private_mode=False, icon=str(web_dir() / "icon.ico"), storage_path=str(server.jobs_dir().parent / "webview"))
    if server.Worker.job:
        server.Worker.job.cancel.set()
    srv.should_exit = True
    thread.join(3)
    os._exit(0)


if __name__ == "__main__":
    main()
