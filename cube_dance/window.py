"""What Cube Dance and Simple CDJ both need from their windows."""

from __future__ import annotations


def true_size(wnd) -> None:
    """Windows makes the window bigger on a scaled screen (150%), and the window library isn't told
    until it's next resized. Until then every click would land in the wrong place."""
    handle = getattr(wnd, "_window", None)
    if getattr(wnd, "name", "") != "glfw" or handle is None:
        return
    import glfw

    wnd._width, wnd._height = glfw.get_window_size(handle)
