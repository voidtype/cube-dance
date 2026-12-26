"""The stamp with the aeroplane printed upside down. The front face is the stamp: a rose-red frame with
white toothed edges, thumped down fresh on every kick while the last print slides away down the depth of the
cube. Across it sits a blue biplane, long wing on top, short wing and two white wheels below: right way up,
right way up, right way up. An inspector's cold white line slides over each one and jumps on the snare.

Before the bass is in, the plane is small and dim, and every eight bars the press changes its habit: the plane
sits, then hops side to side, then taxis across. When the sound falls away it all goes black. The bass coming
back finds the one in a million: the plane slams on at full size on its back, long wing along the floor, white
flashing off its wingtips. Then it rolls inside the frame like that, laps the roof with a white vapour trail, and
from the second drop a twin rolls against it. Every breakdown puts it the right way up again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "4i20 & Mandragora - Rare (Original Mix)", "artist": "", "bpm": 140.0, "seconds": 348}
SWATCHES = {"rose": "#f0103c", "tooth": "#fff0dc", "plane": "#0a50ff", "wash": "#22a8ff", "lens": "#c4f4ff"}
STOPS = (-0.95, 0.5, -0.45, 0.95, 0.0)  # where the inspector looks next


class Bass:
    """Hears the bass come back, and the song get louder with it. ``away`` while it's gone, ``hush`` when nearly all is."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.fast = self.mean = self.loud = self.usual = self.quiet = self.heard = self.time = self.stay = 0.0
        self.peak, self.since, self.drop, self.away, self.hush = 0.03, 999.0, False, False, False

    def hear(self, f, dt, beats):
        self.drop = False
        wave = f.audio.wave
        if dt <= 0 or wave is None or len(wave) < 64:
            return self
        mono = np.asarray(wave).mean(axis=1, dtype=np.float64)
        total = np.cumsum(mono)
        low = float(np.sqrt(np.square((total[24:] - total[:-24]) / 24).mean()))
        now = float(np.sqrt(np.square(np.asarray(wave)).mean()))
        self.heard += beats * (now > 0.004)
        self.time += dt * (now > 0.004)
        self.since = min(999.0, self.since + beats)
        self.fast += (low - self.fast) * (1 - np.exp(-dt / (0.05 if low > self.fast else 0.25)))
        self.mean += (self.fast - self.mean) * (1 - np.exp(-beats / 3))
        self.loud += (now - self.loud) * (1 - np.exp(-dt / 0.3))
        self.usual += (now - self.usual) * (1 - np.exp(-dt / 7))
        usual = self.usual / (1 - np.exp(-self.time / 7) + 1e-3)          # fair from the first second
        ready = self.quiet > 3.5 or self.peak < 0.10
        if (ready and self.fast > max(0.8 * self.peak, 0.17) and self.loud > 1.05 * usual
                and self.since > 24 and self.heard > 16):
            self.drop, self.since, self.quiet = True, 0.0, 0.0
        self.peak = max(self.mean, self.peak * np.exp(-dt / 200), 0.03)
        if self.fast < 0.62 * self.peak:
            self.quiet += beats
        elif self.mean > 0.7 * self.peak:
            self.quiet = 0.0
        self.away = self.quiet > 3.5 and self.since > 4
        self.hush = self.loud < 0.5 * usual and self.since > 4 and self.heard > 16
        self.stay = self.stay + beats if self.mean > 0.15 and not self.away else 0.0   # started in the thick of it
        return self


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
        "hero": Hero("bass"), "bass": Bass(), "score": Score(), "at": at, "front": front, "back": back,
        "pos": 0.0, "thump": 0.0, "snap": 0.0, "roll": 0.0, "goal": 0.0, "bank": 0.0, "prints": [],
        "lens": 0.0, "look": 0, "lap": 0.25, "full": 0.0, "slide": 0.0,
        "fast": 0.0, "peak": 0.05, "found": 0, "since": 999.0, "held": 1.0, "dark": 0.0, "tips": 0.0,
    }


def paint(rgb, colour, much):
    """Lay an opaque colour over what's there, so blue stays blue on red."""
    much = np.clip(much, 0, 1)[:, None]
    rgb *= 1 - much
    rgb += np.asarray(colour, np.float32) * much


def biplane(g, roll, slide=0.0, size=1.0):
    """Both wings, the wheels and the wingtips."""
    c, n = float(np.cos(roll)), float(np.sin(roll))
    x = g.x - slide
    u, v = np.abs(x * c + g.y * n), g.y * c - x * n
    wide = np.where(v > 0, 0.86, 0.54) * size
    wings = np.clip((0.25 - np.abs(np.abs(v) - 0.93)) * 12, 0, 1) * np.clip((wide - u) * 12, 0, 1)
    wheels = wings * (v < 0) * np.clip((0.10 - np.abs(u - 0.33)) * 20, 0, 1)
    tips = np.clip((0.40 - np.abs(np.abs(v) - 0.80)) * 12, 0, 1) * np.clip((u - wide + 0.24) * 12, 0, 1) * (v > 0)
    return wings, wheels, tips


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    F, B, h = st["front"], st["back"], st["hero"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    if f.discontinuity:
        st["prints"].clear()
        st.update(goal=0.0, roll=0.0, full=0.0, found=0, since=999.0, fast=0.0, held=1.0)
        st["bass"].clear()
    step = 0.0 if f.freeze else dt / span * (-1 if f.reverse else 1)
    was = int(np.floor(st["pos"]))
    st["pos"] += step
    st["pos"] += (((f.audio.beat - st["pos"]) + 0.5) % 1.0 - 0.5) * min(1.0, 8 * dt)
    pos = st["pos"]
    tick = int(np.floor(pos)) != was
    drive = s.drive
    st["since"] = min(999.0, st["since"] + dt / span)
    bass = st["bass"].hear(f, dt, abs(step))
    wave = f.audio.wave                      # true loudness: the usual level is evened out
    loud = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.2 * f.audio.level
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-dt / 1.0))
    st["peak"] = max(st["fast"], st["peak"] * np.exp(-dt / 200), 0.05)
    roar = float(np.clip((st["fast"] / st["peak"] - 0.62) * 4, 0, 1))   # loud without a kick is still loud
    drop = bass.drop                         # only where the song really gets louder
    if drop:
        st["found"] += 1
        st["since"] = 0.0
    elif not st["found"] and bass.stay > 40:
        st["found"], st["since"] = 1, 8.0
    since = st["since"]
    alive = 1.0 if since < 4 else min(1.0, 3 * f.energy)
    st["full"] += ((1.0 if since < 4 else max(drive, roar * (s.opened > 24))) - st["full"]) * (1 - np.exp(-dt / (0.03 if since < 2 else 0.6)))
    full = st["full"]                       # how hard the press is running
    st["thump"] = 1.0 if ear.beat or drop else st["thump"] * np.exp(-dt / (0.24 * span))
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-dt / (0.5 * span))
    found = st["found"] > 0 and full > 0.4 and not bass.away    # the misprint has turned up
    held = st["held"] = 0.0 if drop else st["held"] + ((not found) - st["held"]) * (1 - np.exp(-dt / (0.8 * span)))
    # Nearly silent means black, and so does the last beat before a chorus the deck knows of
    gone = 1.0 if (bass.hush or s.togo < 1) and since > 4 else 0.0
    st["dark"] = 0.0 if drop else st["dark"] + (gone - st["dark"]) * (1 - np.exp(-dt / (0.04 if gone else 0.25)))
    st["tips"] = 1.0 if drop else st["tips"] * np.exp(-dt / (1.1 * span))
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
        st["prints"] = [0.0]                 # only ever one of them down the depth
    st["prints"] = [p + abs(step) for p in st["prints"] if p < 1.4]
    if st["prints"] and full > 0.05:
        stack = np.zeros(len(B.idx), np.float32)
        for p in st["prints"]:
            where = 1.0 - 2.0 * min(1.0, p / 0.95)
            stack = np.maximum(stack, np.clip((0.17 - np.abs(B.z - where)) * 14, 0, 1) * min(1.0, 4 * (1.4 - p)) * (0.8 - 0.15 * p))
        bk += np.asarray(c["rose"] * (full * (1 - 0.5 * held)), np.float32) * stack[:, None]

    # --- the frame on the front: wet ink on the kick, then mostly teeth
    teeth = F.shift if found and st["thump"] > 0.5 else F.teeth
    fresh = np.exp(-since / 1.5) if found else 0.0
    ink = max(fresh, 0.03 + full * (0.06 + (0.72 - 0.42 * held) * st["thump"] ** 1.3 + 0.05 * found)) * alive
    fr += np.asarray(c["rose"] * ink, np.float32)
    paint(fr, c["tooth"], teeth * ((0.16 + full * (0.26 + 0.44 * st["thump"]) * (1 - 0.55 * held)) * alive))

    # --- the inspector: slides in the calm, jumps on the snare
    if ear.snap and drive > 0.4:
        st["look"] = (st["look"] + 1) % len(STOPS)
    to = STOPS[st["look"]] if drive > 0.4 else np.sin(pos * np.pi / 8)
    st["lens"] += (to - st["lens"]) * (1 - np.exp(-dt / (0.12 * span if drive > 0.4 else 0.8 * span)))
    wide = 0.085 + 0.05 * st["snap"]
    shine = alive * (0.22 + 0.68 * st["snap"] * full)
    for part, buf, k in ((F, fr, 1.0 - 0.4 * held),) + (((B, bk, 0.3),) if not found else ()):
        line = np.clip((wide - np.abs(part.x - st["lens"])) * 18, 0, 1) * (shine * k)
        buf += np.asarray(c["lens"], np.float32) * line[:, None]
    fr *= s.light
    bk *= s.light

    # --- laps of the roof
    glow = s.hero_light * alive
    if scene in (1, 3):
        st["lap"] = (st["lap"] - step / 4) % 1.0        # once round in a bar
        for part, buf in ((F, fr), (B, bk)):
            tail = (part.around - st["lap"]) % 1.0
            body = part.roof * np.clip((0.09 - np.minimum(tail, 1 - tail)) * 40, 0, 1)
            buf += np.asarray(c["tooth"] * (0.6 * glow), np.float32) * (part.roof * np.clip(1 - tail / 0.45, 0, 1) ** 1.5)[:, None]
            paint(buf, c["plane"], body * glow)

    # --- the plane itself, over the frame
    bright = (0.42 + 0.58 * max(full, h.level * 0.5)) * glow * (1 - 0.6 * held)
    size = 1 - 0.42 * held
    if found and st["found"] > 1 and scene in (0, 2) and since > 8:       # the twin, rolling the other way
        twin = biplane(F, np.pi - roll)[0]
        paint(fr, c["wash"], twin * bright * 0.8)
    wings, wheels, tips = biplane(F, roll, st["slide"], size)
    fr *= (1 - wings)[:, None]
    blue = c["plane"] * (0.75 + 0.25 * st["thump"]) + c["wash"] * 0.35 * h.level
    fr += np.asarray(blue * bright, np.float32) * wings[:, None]
    paint(fr, c["tooth"], wheels * bright)
    if st["tips"] > 0.02:
        paint(fr, c["tooth"], tips * st["tips"])
    rgb[F.idx] = fr * (1 - 0.97 * st["dark"])
    rgb[B.idx] = bk * (1 - st["dark"])
