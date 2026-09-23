"""Windows branding for the Python-hosted CAVLAB panel (Python 3.7+).

Call set_app_identity() before creating Tk, then apply_window_icon(root).
Keep APP_USER_MODEL_ID in sync with scripts/install_shortcut.ps1.

References:
https://learn.microsoft.com/en-us/windows/win32/shell/appids
https://learn.microsoft.com/en-us/windows/win32/winmsg/wm-seticon
https://www.tcl-lang.org/man/tcl8.6/TkCmd/wm.htm#M43
"""

import ctypes
import logging
import sys
from pathlib import Path


APP_USER_MODEL_ID = "CAVLAB.SimControl"
ICON_PATH = Path(__file__).resolve().parents[1] / "assets" / "cavlab-guidance.ico"
_LOG = logging.getLogger(__name__)
_ICON_HANDLES = {}
_USER32 = None


def set_app_identity():
    """Set the process taskbar group before any windows exist; return success.

This does not change another running instance or restart Explorer. Non-Windows
platforms return False. Branding failure must not prevent the panel opening.
"""
    if sys.platform != "win32":
        return False
    try:
        shell32 = ctypes.WinDLL("shell32", use_last_error=True)
        setter = shell32.SetCurrentProcessExplicitAppUserModelID
        setter.argtypes = [ctypes.c_wchar_p]
        setter.restype = ctypes.c_long
        result = setter(APP_USER_MODEL_ID)
        if result < 0:
            raise OSError("SetCurrentProcessExplicitAppUserModelID failed: 0x{:08X}".format(
                result & 0xFFFFFFFF))
        return True
    except (AttributeError, OSError) as exc:
        _LOG.warning("CAVLAB Windows identity: %s", exc)
        return False


def _user32():
    global _USER32
    if _USER32 is not None:
        return _USER32
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    user32.GetAncestor.restype = wintypes.HWND
    user32.LoadImageW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR,
                                 wintypes.UINT, ctypes.c_int, ctypes.c_int,
                                 wintypes.UINT]
    user32.LoadImageW.restype = wintypes.HANDLE
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT,
                                   ctypes.c_size_t, ctypes.c_ssize_t]
    user32.SendMessageW.restype = ctypes.c_ssize_t
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    if hasattr(user32, "GetDpiForWindow"):
        user32.GetDpiForWindow.argtypes = [wintypes.HWND]
        user32.GetDpiForWindow.restype = wintypes.UINT
    if hasattr(user32, "GetSystemMetricsForDpi"):
        user32.GetSystemMetricsForDpi.argtypes = [ctypes.c_int, wintypes.UINT]
        user32.GetSystemMetricsForDpi.restype = ctypes.c_int
    _USER32 = user32
    return user32


def _native_icon(root, path, state):
    """Set icons on Tk's actual top-level wrapper, never a different process."""
    import tkinter as tk
    try:
        if not root.winfo_exists():
            return
        user32 = _user32()
        # winfo_id can identify Tk's client child. wm frame identifies its
        # outer wrapper; GetAncestor provides the native fallback.
        try:
            hwnd = int(str(root.tk.call("wm", "frame", root._w)), 0)
        except (ValueError, tk.TclError):
            hwnd = 0
        if not hwnd:
            hwnd = user32.GetAncestor(root.winfo_id(), 2)  # GA_ROOT
        if not hwnd:
            return
        dpi = user32.GetDpiForWindow(hwnd) if hasattr(user32, "GetDpiForWindow") else 96
        dpi = dpi or 96
        identity = (hwnd, dpi, str(path))
        if identity == state.get("native_identity"):
            return
        for kind, width_metric, height_metric in ((0, 49, 50), (1, 11, 12)):
            # ICON_SMALL/ICON_BIG, SM_CXSMICON/SM_CYSMICON, SM_CXICON/SM_CYICON.
            if hasattr(user32, "GetSystemMetricsForDpi"):
                width = user32.GetSystemMetricsForDpi(width_metric, dpi)
                height = user32.GetSystemMetricsForDpi(height_metric, dpi)
            else:
                width = user32.GetSystemMetrics(width_metric)
                height = user32.GetSystemMetrics(height_metric)
            key = (str(path), width, height)
            handle = _ICON_HANDLES.get(key)
            if not handle:
                handle = user32.LoadImageW(None, str(path), 1, width, height, 0x10)
                if not handle:
                    raise ctypes.WinError(ctypes.get_last_error())
                # LR_LOADFROMFILE handles must not use LR_SHARED. Cache ours
                # for the process lifetime: live windows still reference them.
                # Windows frees them when the process exits.
                _ICON_HANDLES[key] = handle
            user32.SendMessageW(hwnd, 0x80, kind, handle)  # WM_SETICON
        state["native_identity"] = identity
    except (AttributeError, OSError, tk.TclError) as exc:
        if not state.get("reported_error"):
            _LOG.warning("CAVLAB native window icon: %s", exc)
            state["reported_error"] = True


def apply_window_icon(root, icon_path=None):
    """Apply the existing logo to Tk and its Windows wrapper; return success.

    Call on the Tk main thread. The Tk default also brands future dialogs.
    Native icon sizes follow the window DPI; mapping and configuration events
    reapply them only when the native wrapper or its DPI changes.
    """
    if sys.platform != "win32":
        return False
    import tkinter as tk
    path = Path(icon_path) if icon_path is not None else ICON_PATH
    if not path.is_file():
        _LOG.warning("CAVLAB icon file is missing: %s", path)
        return False
    try:
        root.iconbitmap(default=str(path))
        state = getattr(root, "_cavlab_icon_state", None)
        if state is None:
            state = {"path": path, "pending": False}
            root._cavlab_icon_state = state

            def apply_pending():
                state["pending"] = False
                _native_icon(root, state["path"], state)

            def schedule(event=None):
                if event is not None and event.widget is not root:
                    return
                if not state["pending"]:
                    state["pending"] = True
                    root.after_idle(apply_pending)

            state["schedule"] = schedule
            root.bind("<Map>", schedule, add="+")
            root.bind("<Configure>", schedule, add="+")
        else:
            state["path"] = path
            state.pop("native_identity", None)
        state["schedule"]()
        return True
    except tk.TclError as exc:
        _LOG.warning("CAVLAB Tk icon: %s", exc)
        return False
