"""First go on a jet pack: two blowtorch-blue burners and one small tangerine pilot who won't go up straight.

The burners stand at the feet of the two front posts, kicks on the left and snares on the right, and the growl of the
bass opens the gas. Every burst really does push him: he's an orange level line across the posts, with a marker on the
rails above and below, and he tips and skids away from each one. The drop opens both taps, he goes out through the
roof, and a bar later he comes down upside down with the flames roaring from the top. After that he loops the front
of the frame, flies on his side and tumbles. In the second drop somebody comes up to fetch him, looping the other way.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Jet Pack", "artist": "Prolix", "bpm": 174, "seconds": 278}
SWATCHES = {"gas": "#0a3cff", "blue": "#1f9cff", "white": "#e6f6ff", "pilot": "#ff6a08", "visor": "#ffd08a",
            "haze": "#5a12d8"}


def setup(cube):
    at = Place(cube)
    ax, ay = np.abs(at.x), np.abs(at.y)
    # The front square is the stage. The back one is a fainter copy, and the rails between stay dark
    along_z = ~at.post & ~at.corner & (ax > 0.65) & (ay > 0.65)
    deep = (np.where(at.z > 0.6, 1.0, np.where(at.z < -0.6, 0.10, 0.0)) * ~along_z).astype(np.float32)
    upright = (at.post | at.corner) * deep
    flat = ~at.post * deep
    # Distance round the front square, 0 to 4, clockwise from the bottom left
    lap = np.where(ax >= ay, np.where(at.x < 0, (at.y + 1) / 2, 2 + (1 - at.y) / 2),
                   np.where(at.y > 0, 1 + (at.x + 1) / 2, 3 + (1 - at.x) / 2))
    return {"hero": Hero("bass", 45, 260), "score": Score(), "at": at, "deep": deep,
            "left": upright * (at.x < 0), "right": upright * (at.x > 0), "roof": flat * (at.y > 0),
            "floor": flat * (at.y < 0), "lap": lap.astype(np.float32), "up": (at.y + 1) / 2, "over": (at.x + 1) / 2,
            "ragged": (0.09 * (at.lane - 0.5)).astype(np.float32),
            "l": 0.0, "r": 0.0, "roll": 0.0, "tip": 0.0, "x": 0.0, "slide": 0.0, "h": -0.5, "ring": 0.0, "gas": 0.0,
            "spin": 0.0, "surge": 0.0, "gust": 0.0}


def jet(rgb, st, c, mask, gone, length, power):
    """One flame: a hard ragged tip, bright shock diamonds rushing down it and a white-hot root."""
    if length < 0.03 or power < 0.02:
        return
    body = np.clip((length + st["ragged"] * (0.4 + length) - gone) * 16, 0, 1) * mask * power
    shock = (gone * 5 - st["gas"]) % 1 < 0.42
    rgb += c["gas"] * (body * 0.75)[:, None]
    rgb += c["blue"] * (body * shock * 0.75)[:, None]
    rgb += c["white"] * (body * np.clip((0.26 * length - gone) * 10, 0, 1) * 0.95)[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = min(dt / s.span, 0.5)
    if f.discontinuity:
        st.update(l=0.0, r=0.0, roll=0.0, tip=0.0, x=0.0, slide=0.0, h=-0.5)
    alive = min(1.0, 4 * f.energy)
    storm = float(np.clip((s.storm - 0.58) / 0.3, 0, 1))
    drop = storm > 0
    hold = float(np.clip((s.togo - 0.5) / 8, 0.2, 1)) if not drop else 1.0  # the gas runs low before the drop
    drive = max(s.drive, 0.15)

    # The burners: the kick on the left, the snare on the right
    st["l"] = 1.0 if ear.kick or ear.beat and ear.beats % 2 == 0 else st["l"] * np.exp(-beats / 0.75)
    st["r"] = 1.0 if ear.snap or ear.beat and ear.beats % 2 == 1 else st["r"] * np.exp(-beats / 0.75)
    left, right = st["l"] * drive, st["r"] * drive
    st["gas"] += beats * (1.6 + 2.4 * h.level)
    # He tips away from whichever burner is stronger, and slides the way he leans
    st["tip"] += beats * (5.5 * (right - left) - 5.0 * st["roll"] - 1.3 * st["tip"])
    st["roll"] = float(np.clip(st["roll"] + beats * st["tip"], -0.75, 0.75))
    st["slide"] += beats * (-2.2 * st["roll"] - 1.4 * st["x"] - 0.9 * st["slide"])
    st["x"] = float(np.clip(st["x"] + beats * st["slide"], -0.8, 0.8))
    want = -0.62 + 0.75 * min(1.0, left + right) * drive + 0.35 * s.ear.lift
    st["h"] += (want - st["h"]) * (1 - np.exp(-beats / 0.8))
    height, roll, x, flip = st["h"], st["roll"], st["x"], 1

    # What he's up to in the drop
    since = s.since
    act = (0, 1, 3, 2)[s.scene % 4] if s.drops < 2 else (3, 1, 0, 2)[s.scene % 4]
    launch = drop and since < 4
    if drop:
        flip = -1 if act in (0, 3) and s.drops % 2 or act == 0 and s.drops > 1 else 1
        if launch:
            flip, height, roll = 1, -0.8 + 1.5 * since ** 1.6, roll * 0.3
        elif act in (0, 3):
            fall = np.clip((since - 4) / 4, 0, 1) if s.scene == 0 else 1.0
            height = flip * (1.7 * (1 - fall) * -flip * (s.scene == 0) + (st["h"] + 0.1))
    power = alive * hold * (0.55 + 0.45 * max(storm, 0.6 * s.drive))
    growl = h.level * (0.35 * drive + 0.25 * storm)
    up = st["up"] if flip > 0 else 1 - st["up"]
    if launch:
        # Both taps wide open
        full = min(1.3, 0.35 + 2.2 * since)
        jet(rgb, st, c, np.minimum(3 * (st["left"] + st["right"]), 1), up, full, 1.0)
        burst = float(np.clip(since - 0.9, 0, 3.1))  # the hole he leaves in the roof
        rim = np.abs(np.abs(g.x) - 0.35 * burst) < 0.16
        rgb += c["pilot"] * (st["roof"] * rim * (since > 0.9))[:, None]
    elif drop and act == 1:
        # Looping the loop, with a long blue exhaust
        if ear.beat or ear.kick:
            st["surge"] += 0.42
        go = st["surge"] * (1 - np.exp(-beats / 0.3))
        st["surge"] -= go
        st["ring"] += go + 0.45 * beats
        ways = (1, -1) if s.drops >= 2 else (1,)
        for way in ways:
            behind = (way * (st["ring"] - st["lap"])) % 4
            tail = 1.35 if len(ways) == 2 else 2.3
            jet(rgb, st, c, st["deep"], (behind - 0.22) % 4, tail * (0.75 + 0.25 * h.level), power)
            rgb *= (1 - (behind < 0.3) * (st["deep"] > 0))[:, None]
            rgb += (c["pilot"] if way > 0 else c["visor"]) * ((behind < 0.3) * st["deep"] * 1.15)[:, None]
    elif drop and act == 2:
        # On his side: the flames go off along the roof and the floor
        jet(rgb, st, c, st["roof"], st["over"], 0.25 + 0.85 * left + growl, power)
        jet(rgb, st, c, st["floor"], 1 - st["over"], 0.25 + 0.85 * right + growl, power)
    else:
        more = 0.55 + 0.35 * storm
        jet(rgb, st, c, st["left"], up, 0.13 + more * left + growl, power)
        jet(rgb, st, c, st["right"], up, 0.13 + more * right + growl, power)

    # The growl shakes the far rail, wider and bluer the more it opens up
    if act != 1 or not drop:
        rail = st["roof"] if flip > 0 else st["floor"]
        if drop and act == 2:
            rail, reach = st["left"] + st["right"], np.abs(g.y)
        else:
            reach = np.abs(g.x)
        teeth = (reach * (3 + 4 * h.pitch) - 0.7 * st["gas"]) % 1 < 0.55
        rgb += (c["haze"] + (c["blue"] - c["haze"]) * h.pitch) * (
            rail * teeth * (reach < 0.25 + 0.8 * h.level) * h.level * drive * hold * alive * 0.95)[:, None]

    # The pilot, always on top: a level line across the posts and a marker over and under him
    if not (drop and act == 1) or launch:
        if drop and act == 3 and not launch:
            st["spin"] += beats * (0.5 + 0.9 * st["l"])
            roll = 0.95 * np.sin(st["spin"] * 1.6)
        elif drop and act == 2:
            roll *= 1.4
        wobble = 0.03 * np.sin(31 * f.t) * (1 - storm)
        arms = np.abs(g.y - height - wobble - roll * np.sign(g.x)) < 0.17
        belt = np.abs(g.x - x - wobble) < 0.20
        man = np.maximum(arms * (st["left"] + st["right"]), belt * (st["roof"] + st["floor"]) * (0.9 if not launch else 0.0))
        rgb *= (1 - np.minimum(man * 3, 1))[:, None]
        glow = alive * (0.5 + 0.5 * hold) * (0.85 + 0.35 * max(st["l"], st["r"]))
        rgb += c["pilot"] * (man * glow * s.hero_light)[:, None]
    rgb *= s.light if s.light > 0.3 or drop else max(s.light, 0.3 * s.hero_light)
