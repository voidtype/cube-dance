"""A black monolith comes down through the roof. You only know it by the bone-white light leaking round
its rim, creeping down the front posts a notch a beat, and by hundreds of rust-red dots on the floor that
scatter from its shadow. At the drop it lands and splits: a gap of white light tears open in the middle of
the front, wrenched wide by every growl of the bass, and the dots turn round and pour into it. Every eight
bars it breaks another way: down the middle, across the waist, or into slabs that slide past each other.
The second drop splits it across the waist first, and the dots swarm both up and down the posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Messiah - Noisia Remix", "artist": "Konflict", "bpm": 175.0, "seconds": 424}
SWATCHES = {"bone": "#ffe6c4", "rust": "#ff2606", "blood": "#8a0600"}


def setup(cube):
    at = Place(cube)
    onpost = (np.abs(at.x) > 0.74) & (np.abs(at.z) > 0.74)
    side = np.where(np.abs(at.z) > 0.74, at.x, at.z)  # how far across its own face each light is
    flat = np.where(onpost, np.sign(side), side)
    # The way a dot runs: from the middle of the floor out, up a post, and in along the roof
    way = np.where(at.y < -0.74, np.abs(side), np.where(at.y > 0.74, 4 - np.abs(side), 2 + at.y))
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "flat": flat.astype(np.float32),
            "way": way.astype(np.float32), "post": onpost & (np.abs(at.y) < 0.8),
            "face": np.where(at.z > 0.7, 1.0, np.where(at.z < -0.7, 0.30, 0.45)).astype(np.float32),
            "row": (at.lane * 61).astype(int), "luck": cube.rng.random((61, 256)).astype(np.float32),
            "down": 0.0, "run": 0.0, "gap": 0.0, "slide": 0.0, "kick": 0.0, "snare": 0.0, "scare": 0.0, "land": 99.0}


def dots(s_, run, share, fine=9.0):
    """Little lamps that all walk the same way, each strip with its own crowd."""
    u = s_["way"] * fine + run
    cell = np.floor(u).astype(int)
    return (s_["luck"][s_["row"], cell % 256] < share) & (u - cell < 0.62)


def render(f, rgb):
    s_, c, dt = f.state, f.colour, f.dt
    h, g = s_["hero"], s_["at"]
    s = s_["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        s_.update(down=0.0, land=99.0, gap=0.0)
    alive, drive = min(1.0, 3 * f.energy), s.drive
    x, y, flat, face = g.x, g.y, s_["flat"], s_["face"]

    def ease(name, to, up, down=None):
        s_[name] += (to - s_[name]) * (1 - np.exp(-beats / (up if to > s_[name] else down or up)))

    s_["kick"] = 1.0 if ear.kick else s_["kick"] * np.exp(-beats / 0.5)
    s_["snare"] = 1.0 if ear.snap else s_["snare"] * np.exp(-beats / 0.5)
    s_["land"] += beats
    if s.drop:
        s_["land"], s_["down"] = 0.0, 1.0
    storm = float(np.clip(s.storm * 2.2 - 0.45, 0, 1))
    growl = h.level * alive

    # It sinks a notch on every beat. After a drop it's back up in the roof, to come again.
    if storm < 0.3:
        if ear.beat:
            s_["down"] = min(0.78, s_["down"] + 0.011)
        if s.drops and s_["land"] > 24 and s_["down"] > 0.85:
            s_["down"] = 0.15
        if s.togo < 16:
            ease("down", 0.9, 8.0)
    elif s_["land"] < 90:
        s_["down"] = 1.0
    whole = 1 - storm
    if whole > 0.02:
        hem = 1.05 - 2.0 * s_["down"] - 0.05 * s_["kick"]  # the bottom of the monolith
        up = y - hem
        # Light leaks past its sides and lies along its lower rim
        leak = np.clip(up * 10 + 0.5, 0, 1) * np.clip(1 - up / (0.55 + 0.9 * growl + 0.5 * s_["snare"]), 0, 1)
        rim = np.clip(1.5 - np.abs(up) / 0.07, 0, 1)
        flush = 0.35 + 0.35 * growl + 0.5 * s_["snare"]
        rgb += c["bone"] * ((leak * flush + rim) * (s_["post"] | g.corner) * face * whole * alive)[:, None]
        # its outline against the roof, two sides of it flaring on the snare
        wide = 0.30 + 0.35 * s_["down"]
        slot = np.clip(1.5 - np.abs(np.abs(flat) - wide) / (0.07 + 0.12 * s_["snare"]), 0, 1)
        rgb += c["bone"] * (slot * (y > 0.74) * face * whole * alive * (0.45 + 0.6 * s_["snare"]))[:, None]
        # The crowd underneath, pushed outwards and up the posts by each kick
        ease("scare", s_["kick"] * drive, 0.05, 0.6)
        s_["run"] -= beats * whole * (0.5 + 3.0 * s_["scare"] + 1.5 * s_["down"])
        room = (y < hem - 0.1) & (y < -0.2 + 0.5 * s_["scare"])
        shy = np.clip((np.abs(flat) - 0.62 * s_["down"]) * 8, 0, 1)
        crowd = dots(s_, s_["run"], 0.34 + 0.22 * drive) * room * shy
        rgb += c["rust"] * (crowd * np.maximum(face, 0.4) * whole * alive * (0.55 + 0.6 * s_["kick"]))[:, None]
    if storm > 0.02:
        kind = (s.scene + (1 if s.drops % 2 == 0 else 0)) % 3
        slam = float(np.exp(-s_["land"] / 3))
        ease("gap", 0.07 + 0.26 * growl ** 2 + 0.14 * s_["kick"] + 0.22 * slam, 0.10, 0.35)
        gap, front_only = s_["gap"], np.where(g.z > 0.7, 1.0, np.where(g.z < -0.7, 0.10, 0.22))
        if kind == 0:      # split down the middle
            off, home = np.abs(flat), s_["way"]
        elif kind == 1:    # snapped across the waist
            off, home = np.abs(y) * 1.05, np.abs(y)
        else:              # slabs sliding past each other, the roof one way and the floor the other
            s_["slide"] += beats * 0.25
            turn = np.where(y > 0, 1, -1) * s_["slide"]
            off, home = np.abs((flat * 0.75 + turn) % 1.0 - 0.5) * 1.5, s_["way"]
        torn = np.clip((gap - off) * 12, 0, 1)
        lip = np.clip(1.5 - np.abs(off - gap) / 0.06, 0, 1)
        # White at the broken edge and red hot further in
        core = np.clip(1.2 - off / max(gap, 0.05), 0, 1)
        power = storm * alive * (0.45 + 0.55 * growl)
        rgb += (c["rust"] * (1 - core)[:, None] + c["bone"] * core[:, None]) * (torn * power * front_only)[:, None]
        rgb += c["bone"] * (lip * storm * alive * front_only)[:, None]
        # Everyone pours in: dots run along the frame to the gap, faster with the bass
        s_["run"] += beats * storm * (3.0 + 4.0 * growl)
        if kind == 1:
            u = np.abs(y) * 9 + s_["run"]
            cell = np.floor(u).astype(int)
            pour = (s_["luck"][s_["row"], cell % 256] < 0.55) & (u - cell < 0.62) & (np.abs(y) < 0.97)
        else:
            pour = dots(s_, s_["run"], 0.40)
        rgb += c["rust"] * (pour * (1 - torn) * face * (g.z > -0.7) * storm * alive * (0.55 + 0.5 * s_["kick"]))[:, None]
        # The snare hits the outside of both halves
        edge = g.corner if kind == 1 else s_["post"] & (np.abs(y) < 0.25 + 0.75 * s_["snare"])
        rgb += c["bone"] * (edge * (g.z > 0.7) * s_["snare"] * storm * 0.95)[:, None]
        if s_["land"] < 4:  # the landing: a shock that runs from the floor up the posts
            front = -1.0 + 1.1 * s_["land"]
            rgb += c["bone"] * (np.clip(1.5 - np.abs(y - front) / 0.16, 0, 1) * np.exp(-s_["land"] / 2) * face)[:, None]
    # Growls leave a dull red heat along the floor, so the dark has a bottom
    rgb += c["blood"] * ((y < -0.74) * face * growl * 0.35)[:, None]
    rgb *= s.light
    # The last thing left before it lands is the slot of light under it
    if s.light < 0.9:
        slit = (np.abs(y + 0.74) < 0.10) & (g.z > 0.7)
        rgb += c["bone"] * (slit * (1 - s.light) * s.hero_light * 0.8)[:, None]
