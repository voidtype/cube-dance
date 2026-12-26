"""Toes over a cliff. The top front edge glows pale rock-rose and ten small toes curl over its lip, shuffling to the tune; far
below lies an ultramarine sea that swells with the bass. Now and then somebody goes: one ivory streak leaves the middle of the
edge, arms out along it, straight down both posts, hands together on the floor, and the blue parts there and shuts again.
Before the chorus the toes draw back and the sea sinks to a thread. Then the dives come every other beat into a high running
sea, later from all four sides at once, and at last they leap back up out of the water too."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Edge of Desire", "artist": "Jonas Blue", "bpm": 123.0, "seconds": 252}
SWATCHES = {"rose": "#ff6f86", "toe": "#ffd2b8", "deep": "#1220ff", "crest": "#2aa0ff", "ivory": "#fff6dc"}


def setup(cube):
    g = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (g.x, g.y, g.z))
    ax, ay, az = np.abs(x), np.abs(y), np.abs(z)
    third = np.minimum(np.minimum(ax, ay), az)
    flat = ay > 0.70
    # The way down: 0 in the middle of a top edge, 1 at the post, 3 at its foot, 4 in the middle of the floor edge
    way = np.where(flat, np.where(y > 0, np.maximum(third, np.where(z > 0.68, ax, 0) * 1.0), 4 - np.where(z > 0.68, ax, third)), 2 - y)
    lip = (z > 0.68) & (y > 0.68)
    toe = (x + 0.9) / 1.8 * 10
    f32 = lambda v: np.asarray(v, np.float32)
    return {"hero": Hero("lead", 280, 1100), "score": Score(), "x": x, "y": y, "z": z, "ax": ax, "way": f32(way), "front": z > 0.68,
            "lip": lip, "toe": np.clip(np.floor(toe), 0, 9).astype(int), "in_toe": f32(np.abs(toe % 1 - 0.5)), "on_toe": lip & (ax < 0.9),
            "run": f32(np.where(flat, 0.9 * x + 0.7 * z, 1.1 * y + 0.7 * z)), "curl": np.zeros(10), "level": -1.0, "flow": 0.0,
            "dives": [], "parts": [], "count": 0, "kick": 0.0, "clap": 0.0, "k_gap": 9.0, "s_gap": 9.0, "step": 0}


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q.update(dives=[], parts=[], count=0, level=-1.0)
    alive = min(1.0, 4 * f.energy)
    for name, gap, hit, least in (("kick", "k_gap", ear.kick or ear.beat and s.drive > 0.3, 0.8), ("clap", "s_gap", ear.snap, 1.6)):
        q[gap] += beats
        if hit and q[gap] > least:
            q[name], q[gap] = 1.0, 0.0
        else:
            q[name] *= np.exp(-beats / 0.45)
    kick, clap = q["kick"], q["clap"]
    storm = float(np.clip((s.storm - 0.42) / 0.1, 0, 1))
    build = float(np.clip((s.togo - 0.5) / 8, 0, 1)) if s.togo < 8.5 else 1.0
    kind = (s.scene + max(0, s.drops - 1)) % 3
    x, y = q["x"], q["y"]

    # --- somebody goes
    if ear.beat:
        q["count"] += 1
        every = 2 if storm > 0.5 else 8 if s.drive > 0.5 else 16
        if s.drop or (q["count"] % every == 0 and build > 0.9):
            up = storm > 0.5 and kind == 2 and q["count"] % 4 == 0
            q["dives"].append([0.0, up])
    elif s.drop:
        q["dives"].append([0.0, False])
    fall = 2.0 if storm > 0.5 else 3.0
    streak = np.zeros_like(y)
    around = q["front"] | (storm > 0.5 and kind == 1)
    left = []
    for dive in q["dives"][-4:]:
        dive[0] += beats / fall
        t, up = dive
        head = 4.0 * (t ** 1.5 if not up else 1 - (1 - min(t, 1)) ** 1.5 if t < 1 else t)
        if head > 5.2 or t > 1.5:
            continue
        left.append(dive)
        if not up and t >= 1 and len(dive) == 2 and not any(p < 0.05 for p in q["parts"]) and t - beats / fall < 1:
            q["parts"] = q["parts"][-1:] + [0.0]
        back = head - (4 - q["way"] if up else q["way"])
        tail = 0.60 + 0.5 * min(t, 1)
        streak = np.maximum(streak, ((back > 0) & (back < tail)) * np.where(back < 0.6 * tail, 1.0, 0.5))
    q["dives"] = left

    # --- the sea
    q["parts"] = [p + beats / 1.8 for p in q["parts"] if p < 1]
    q["flow"] += beats * (0.10 + 0.25 * s.drive)
    want = -0.98 + build * (0.10 + 0.28 * s.drive + 0.55 * storm + 0.22 * ear.rumble * s.drive)
    q["level"] += (want - q["level"]) * (1 - np.exp(-beats / (0.25 if s.since < 4 else 0.8)))
    swell = 0.08 * np.sin(2.4 * x + 6.28 * q["flow"]) * (0.4 + s.drive) + 0.24 * kick * s.drive * (0.3 + 0.7 * q["ax"])
    depth = q["level"] + swell + 0.06 * np.sin(6.28 * 0.125 * f.t / s.span) - y
    wave = (q["run"] * 1.3 - 2 * q["flow"]) % 1
    under = (depth > 0) & (wave < 0.36 + 0.20 * kick)
    gap = np.zeros_like(y, bool)
    foam = gap
    for p in q["parts"]:  # it parts where the hands went in, and shuts
        wide = 0.95 * np.sin(np.pi * min(1.0, p) ** 0.6)
        low = y < -0.65
        gap = gap | (low & (q["ax"] < wide) & q["front"])
        foam = foam | (low & (np.abs(q["ax"] - wide) < 0.09) & q["front"])
    top = (depth > 0) & (depth < 0.10 + 0.05 * storm) & (np.abs(y) < 0.98)
    rgb += c["deep"] * (under * ~gap * (0.60 + 0.40 * kick) * alive)[:, None]
    rgb += c["crest"] * (top * ~gap * 0.8 * alive)[:, None]

    # --- the edge and the toes
    if h.note or (ear.beat and s.drive > 0.5):
        q["curl"][(q["step"] * 3) % 10] = 1.0  # one toe, then another, never its neighbour
        if h.note:
            q["curl"][9 - (q["step"] * 3) % 10] = 1.0
        q["step"] += 1
    q["curl"] *= np.exp(-beats / 1.1)
    edge = q["lip"] * (0.22 + 0.55 * clap * s.drive) * (1 - 0.9 * storm * (1 - clap)) * (0.3 + 0.7 * build)
    rgb += c["rose"] * (edge * alive)[:, None]
    if clap > 0.1 and s.drive > 0.5:  # evening light on the rest of the clifftop
        rgb += c["rose"] * ((y > 0.9) * ~q["front"] * clap * 0.7 * alive)[:, None]
    rgb *= s.light
    glow = q["curl"][q["toe"]]
    foot = q["on_toe"] & (q["in_toe"] < 0.24 + 0.12 * glow) & (y > 1.0 - (0.05 + 0.30 * np.maximum(glow, 0.25)) * build)
    foot = foot * (0.5 + 0.5 * glow) * s.hero_light * alive * (1 - 0.5 * storm)
    rgb *= (1 - foot)[:, None]
    rgb += c["toe"] * foot[:, None]
    line = np.clip(streak * around + foam * 0.9, 0, 1) * s.hero_light * alive
    rgb *= (1 - line)[:, None]
    rgb += c["ivory"] * line[:, None]
