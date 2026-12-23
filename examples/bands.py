"""Minimal program. Bass drives red, mids green and treble blue."""

API = 1


def render(frame, rgb):
    rgb[:] = (frame.audio.bass, frame.audio.mid, frame.audio.treble)
