"""The stamp with the aeroplane printed upside down. The front face is the stamp: a rose-red frame with
white toothed edges, thumped down fresh on every kick while the last print slides away down the depth of the
cube. Across it sits a blue biplane, long wing on top, short wing and two white wheels below: right way up,
right way up, right way up. An inspector's cold white line slides over each one and jumps on the snare.

Every eight bars the press changes its habit: the plane sits, then hops side to side, then taxis across.
In a breakdown only the teeth and a pale plane are left, rocking on the air. The drop finds the one in a
million: the frame stays put and the plane inside is on its back, long wing along the floor. Then it rolls
inside the frame like that, pulling blue wash down the depth, laps the roof with a white vapour trail, and from the
second drop a twin rolls against it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "4i20 & Mandragora - Rare (Original Mix)", "artist": "", "bpm": 140.0, "seconds": 348}
SWATCHES = {"rose": "#f0103c", "tooth": "#fff0dc", "plane": "#0a50ff", "wash": "#22a8ff", "lens": "#c4f4ff"}
STOPS = (-0.95, 0.5, -0.45, 0.95, 0.0)  # where the inspector looks next


class Side:
    """Some of the lights, with their places, so each part is only worked out where it shows."""

    def __init__(self, g, idx):
        self.idx = idx
        for name in ("x", "y", "z", "lane", "around"):
            setattr(self, name, getattr(g, name)[idx].astype(np.float32))


def setup(cube):
    at = Place(cube)
    front, back = Side(at, np.flatnonzero(at.z > 0.76)), Side(at, np.flatnonzero(at.z <= 0.76))
    for side in (front, back):
        along = np.where(np.abs(side.x) < np.abs(side.y), side.x, side.y)
        side.teeth = ((along * 5) % 1.0 < 0.32).astype(np.float32)
        side.shift = ((along * 5 + 0.5) % 1.0 < 0.32).astype(np.float32)
        side.roof = np.clip((side.y - 0.72) * 12, 0, 1)
    return {
        "hero": Hero("bass"), "score": Score(), "at": at, "front": front, "back": back,
        "pos": 0.0, "thump": 0.0, "snap": 0.0, "roll": 0.0, "goal": 0.0, "bank": 0.0, "prints": [],
        "lens": 0.0, "look": 0, "lap": 0.25, "wind": 0.0, "full": 0.0, "slide": 0.0,
        "fast": 0.0, "slow": 0.0, "peak": 0.05, "heard": 0.0, "found": 0, "since": 999.0,
    }


def paint(rgb, colour, much):
    """Lay an opaque colour over what's there, so blue stays blue on red."""
    much = np.clip(much, 0, 1)[:, None]
    rgb *= 1 - much
    rgb += np.asarray(colour, np.float32) * much


def biplane(g, roll, slide=0.0):
    """Both wings and the wheels, drawn through the whole depth of the cube."""
    c, n = float(np.cos(roll)), float(np.sin(roll))
    x = g.x - slide
    u, v = np.abs(x * c + g.y * n), g.y * c - x * n
    wide = np.where(v > 0, 0.80, 0.50)
    wings = np.clip((0.25 - np.abs(np.abs(v) - 0.93)) * 12, 0, 1) * np.clip((wide - u) * 12, 0, 1)
    wheels = wings * (v < 0) * np.clip((0.10 - np.abs(u - 0.33)) * 20, 0, 1)
    return wings, wheels


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    F, B, h = st["front"], st["back"], st["hero"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    if f.discontinuity:
        st["prints"].clear()
        st.update(goal=0.0, roll=0.0, full=0.0, found=0, since=999.0, fast=0.0, slow=0.0, heard=0.0)
    step = 0.0 if f.freeze else dt / span * (-1 if f.reverse else 1)
    was = int(np.floor(st["pos"]))
    st["pos"] += step
    st["pos"] += (((f.audio.beat - st["pos"]) + 0.5) % 1.0 - 0.5) * min(1.0, 8 * dt)
    pos = st["pos"]
    tick = int(np.floor(pos)) != was
    drive = s.drive
    st["since"] = min(999.0, st["since"] + dt / span)
    # A song this hard also jumps up a level with no breakdown first
    wave = f.audio.wave                      # true loudness: the usual level is evened out
    loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.2 * f.audio.level
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 1.0))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-dt / 7.0))
    st["heard"] += dt
    usual = st["slow"] / (1 - np.exp(-st["heard"] / 7.0) + 1e-3)         # fair from the first second
    st["peak"] = max(st["fast"], st["peak"] * np.exp(-dt / 200), 0.05)
    roar = float(np.clip((st["fast"] / st["peak"] - 0.62) * 4, 0, 1))   # loud without a kick is still loud
    leap = ear.beat and s.opened > 88 and drive > 0.6 and st["fast"] > 1.36 * usual and st["since"] > 32
    drop = s.drop or leap
    if drop:
        st["found"] += 1
        st["since"] = 0.0
    since = st["since"]
    alive = 1.0 if since < 4 else min(1.0, 3 * f.energy)
    st["full"] += ((1.0 if since < 4 else max(drive, roar * (s.opened > 24))) - st["full"]) * (1 - np.exp(-dt / (0.03 if since < 2 else 0.6)))
    full = st["full"]                       # how hard the press is running
    st["thump"] = 1.0 if ear.beat or drop else st["thump"] * np.exp(-dt / (0.24 * span))
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-dt / (0.5 * span))
    st["wind"] = (st["wind"] + step * (0.35 + 0.5 * full)) % 1000.0
    found = st["found"] > 0 and full > 0.4 and since < 130     # the misprint has turned up
    scene = int(since // 32) % 4 if found else -1
    act = s.opened // 32 % 3

    # --- the plane's roll
    if drop:
        st["goal"] = np.pi * (2 * np.floor(st["roll"] / (2 * np.pi) + 0.5) + 1)   # on its back
        st["roll"] = st["goal"]
    elif found and since > 8:
        if scene in (0, 2):
            st["goal"] += step * np.pi / 4   # a full roll every two bars
        elif scene == 3 and tick:
            st["goal"] += np.pi / 2          # snapped over by the kick
        elif scene == 1:                     # level again, still upside down
            st["goal"] += (np.pi * (2 * np.floor(st["goal"] / (2 * np.pi)) + 1) - st["goal"]) * (1 - np.exp(-dt / span))
    elif not found:
        st["goal"] = 2 * np.pi * round(st["goal"] / (2 * np.pi))
    st["roll"] += (st["goal"] - st["roll"]) * (1 - np.exp(-dt / (0.18 * span if found else 1.5 * span)))
    side = 1 if int(np.floor(pos)) % 2 else -1
    rock = 0.24 * np.sin(pos * np.pi / 8) * (1 - full) + (0.10 + 0.16 * (act == 1)) * h.level * full * side
    st["bank"] += (rock - st["bank"]) * (1 - np.exp(-dt / (0.2 * span)))
    roll = st["roll"] + st["bank"]
    if found or act == 0 or full < 0.4:
        to = 0.0
    elif act == 1:
        to = 0.42 * side
    else:                                    # taxi: in from the left, out on the right, every bar
        to = (pos / 4 % 1.0) * 3.6 - 1.8
    quick = act == 2 and not found and full >= 0.4
    st["slide"] = to if quick else st["slide"] + (to - st["slide"]) * (1 - np.exp(-dt / (0.15 * span)))

    fr = np.zeros((len(F.idx), 3), np.float32)
    bk = np.zeros((len(B.idx), 3), np.float32)
    # --- the prints sliding away down the depth
    if ear.beat and drive > 0.4:
        st["prints"] = st["prints"][-1:] + [0.0]
    st["prints"] = [p + abs(step) for p in st["prints"] if p < 2.4]
    if st["prints"] and full > 0.05:
        stack = np.zeros(len(B.idx), np.float32)
        for p in st["prints"]:
            where = 1.0 - 2.0 * min(1.0, p / 1.6)
            stack = np.maximum(stack, np.clip((0.17 - np.abs(B.z - where)) * 14, 0, 1) * min(1.0, 1.6 * (2.4 - p)) * (0.8 - 0.15 * p))
        bk += np.asarray(c["rose"] * full, np.float32) * stack[:, None]

    # --- the frame on the front: wet ink on the kick, then mostly teeth
    teeth = F.shift if found and st["thump"] > 0.5 else F.teeth
    ink = (0.03 + full * (0.06 + 0.62 * st["thump"] ** 1.3 + 0.04 * found)) * alive
    fr += np.asarray(c["rose"] * ink, np.float32)
    paint(fr, c["tooth"], teeth * ((0.16 + full * (0.24 + 0.40 * st["thump"])) * alive))

    # --- the inspector: slides in the calm, jumps on the snare
    if ear.snap and drive > 0.4:
        st["look"] = (st["look"] + 1) % len(STOPS)
    to = STOPS[st["look"]] if drive > 0.4 else np.sin(pos * np.pi / 8)
    st["lens"] += (to - st["lens"]) * (1 - np.exp(-dt / (0.12 * span if drive > 0.4 else 0.8 * span)))
    wide = 0.085 + 0.05 * st["snap"]
    shine = alive * (0.22 + 0.68 * st["snap"] * full)
    for part, buf, k in ((F, fr, 1.0), (B, bk, 0.4)):
        line = np.clip((wide - np.abs(part.x - st["lens"])) * 18, 0, 1) * (shine * k)
        buf += np.asarray(c["lens"], np.float32) * line[:, None]
    fr *= s.light
    bk *= s.light

    # --- the wash it pulls down the depth, and laps of the roof
    glow = s.hero_light * alive
    if found:
        wings, _ = biplane(B, roll, st["slide"])
        streak = (B.z * 1.5 + st["wind"] * 2 + B.lane) % 1.0 < 0.5
        bk += np.asarray(c["wash"] * (full * (0.40 + 0.40 * h.level) * glow), np.float32) * (wings * streak)[:, None]
    if scene in (1, 3):
        st["lap"] = (st["lap"] - step / 4) % 1.0        # once round in a bar
        for part, buf in ((F, fr), (B, bk)):
            tail = (part.around - st["lap"]) % 1.0
            body = part.roof * np.clip((0.09 - np.minimum(tail, 1 - tail)) * 40, 0, 1)
            buf += np.asarray(c["tooth"] * (0.6 * glow), np.float32) * (part.roof * np.clip(1 - tail / 0.45, 0, 1) ** 1.5)[:, None]
            paint(buf, c["plane"], body * glow)

    # --- the plane itself, over the frame
    bright = (0.42 + 0.58 * max(full, h.level * 0.5)) * glow
    if found and st["found"] > 1 and scene in (0, 2) and since > 8:       # the twin, rolling the other way
        twin, _ = biplane(F, np.pi - roll)
        paint(fr, c["wash"], twin * bright * 0.8)
    wings, wheels = biplane(F, roll, st["slide"])
    fr *= (1 - wings)[:, None]
    blue = c["plane"] * (0.75 + 0.25 * st["thump"]) + c["wash"] * 0.35 * h.level
    fr += np.asarray(blue * bright, np.float32) * wings[:, None]
    paint(fr, c["tooth"], wheels * bright)
    rgb[F.idx] = fr
    rgb[B.idx] = bk
