"""A strangler fig. Four pale trunks stand in the dark and bark-coloured strands creep out of the middle of
the roof, over the corners and down round them, crossing as they wind, until they meet under the floor rails.
Kicks push a bulge of sap down every strand, the snare lights the knots where strands cross, and each clear
note hangs a pink fig on the front. At the drop the strands wind tight, the trunks inside are gone, and green
light pours out through the gaps of a hollow tower. The second time the tower itself has turned green, and
what pours through it is gold."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Embrace", "artist": "KOAN Sound", "bpm": 170, "seconds": 166}
SWATCHES = {"trunk": "#b9ccff", "bark": "#d9873f", "bone": "#ffe2b8", "leaf": "#18ff4a", "moss": "#0a9a3c",
            "gold": "#ffb01e", "fig": "#ff2f78"}
ARM, END = 1.3, 5.2  # metres from the middle of the roof edge to a corner, and on to the middle of the floor edge


def setup(cube):
    x, y, z = np.asarray(cube.xyz, np.float32).T
    ax, az = np.abs(x), np.abs(z)
    along_x, along_z = ax < 0.95, az < 0.95
    rail = (along_x | along_z) & (np.abs(y) > 0.95)
    out = np.where(along_x, ax, az)  # from the middle of a rail towards its corner
    down = np.where(rail, np.where(y > 0, out, END - out), ARM + (ARM - y))
    # The angle round the truss each light sits on, mirrored left to right so the arms close evenly
    side = np.where(along_x, az, ax) - 1.16
    ang = np.where(rail, np.arctan2(np.abs(y) - 1.16, side), np.arctan2(az - 1.16, ax - 1.16))
    ang = ang + np.where(z > 0, 0.0, 0.8)
    return {"hero": Hero("lead", 320, 1000), "score": Score(), "at": Place(cube),
            "down": down.astype(np.float32), "lean": (0.75 * np.sin(ang)).astype(np.float32), "back": (0.75 * np.cos(ang)).astype(np.float32),
            "core": ~rail & (np.abs(ax - az) < 0.16), "rail": rail, "x": x, "y": y, "z": z,
            "front": np.where(z > 0.9, 1.0, 0.7).astype(np.float32),
            "grown": 0.9, "turn": 0.0, "wind": 2.4, "pour": 0.0, "sap": [], "figs": [], "side": 1,
            "squeeze": 0.0, "knot": 0.0, "low": 0.0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["sap"], st["figs"] = [], []
    down = st["down"]
    alive = min(1.0, 3 * f.energy)
    drive, storm = s.drive, min(1.0, s.storm) if s.drops else 0.0
    hush = float(np.clip(s.togo / 8, 0, 1)) if s.togo < 8 else 1.0  # everything thins before a drop
    second = s.drops >= 2
    hit = float(np.exp(-s.since / 3.0))

    # --- growing and turning
    st["grown"] = END if s.drops else min(END, st["grown"] + beats * (0.008 + 0.028 * drive) + 0.028 * h.note * (dt > 0))
    grown = st["grown"]
    st["wind"] += (2.4 + 1.5 * storm - st["wind"]) * (1 - np.exp(-dt / 0.25))
    st["squeeze"] = 1.0 if ear.kick else st["squeeze"] * np.exp(-beats / 0.7)
    st["knot"] = 1.0 if ear.snap else st["knot"] * np.exp(-beats / 0.6)
    st["low"] += (ear.rumble - st["low"]) * (1 - np.exp(-dt / 0.12))
    spin = 0.12 + 0.35 * drive + 0.55 * storm
    st["turn"] += (-1 if f.reverse else 1) * beats * spin
    turn, k = st["turn"], st["wind"]

    # --- two strands wound opposite ways round every truss
    wide = (0.40 + 0.24 * st["squeeze"] * drive) * (0.45 + 0.55 * hush)
    edge = np.cos(wide)
    one = np.clip((np.cos(st["lean"] - k * down + turn) - edge) * 12, 0, 1)
    two = np.clip((np.cos(st["back"] + k * down - turn * (0.7 if s.scene % 2 == 0 else -1.0)) - edge) * 12, 0, 1)
    there = np.clip((grown - down) * 12, 0, 1) if grown < END else 1.0
    strand = np.maximum(one, two) * there
    knot = one * two * there
    bark = (0.56 + 0.26 * drive + 0.22 * hit) * (0.4 + 0.6 * hush)
    tone = c["moss"] * 0.9 + c["leaf"] * 0.15 if second else c["bark"]
    rgb += np.outer(strand * bark * alive * st["front"], tone)

    # --- sap: each kick sends a bulge out of the roof and down all four arms
    if ear.kick and drive > 0.35:
        st["sap"] = st["sap"][-3:] + [0.0]
    st["sap"] = [p + beats * 3.0 for p in st["sap"] if p < END + 0.5]
    for p in st["sap"]:
        bulge = np.clip(2.4 - np.abs(down - p) / 0.11, 0, 1) * there
        rgb += np.outer(bulge * (0.5 + 0.5 * strand) * 0.9 * drive * hush, c["bone"] if second else c["bark"] * 0.6 + c["bone"] * 0.4)
    rgb += np.outer(knot * st["knot"] * drive * 0.9 * hush, c["bone"])
    if grown < END:  # the growing tips are green
        rgb += np.outer(np.clip(2 - np.abs(down - grown) / 0.11, 0, 1) * (0.45 + 0.5 * h.shine) * alive, c["leaf"])

    # --- the trunks inside: pale, breathing with the bass, and gone after the drop
    if not s.drops:
        breath = 0.26 + 0.10 * np.sin(0.4 * turn + 1.5 * st["y"]) + 0.26 * st["low"] * drive + 0.45 * st["knot"] * drive
        flare = np.exp(-np.square((s.togo - 7) / 0.9)) if s.togo < 12 else 0.0
        rgb += np.outer(st["core"] * (1 - 0.8 * strand) * (breath * hush**2 + 0.6 * flare) * alive, c["trunk"])
    else:
        # --- light pouring through the gaps
        st["pour"] += beats * (0.10 + 0.16 * drive + 0.10 * storm)
        gap = 1 - strand
        scene = s.scene % 3 if storm > 0.5 else 3
        fall = down * 0.55 - st["pour"]
        if scene == 0:  # sheets that fall down all four arms
            beam = np.clip((np.cos(2 * np.pi * fall) - 0.6 + 0.5 * hit) * 5, 0, 1)
        elif scene == 1:  # shafts from a lamp turning inside: they rake the front from side to side
            beam = np.clip((np.cos(4 * np.arctan2(st["z"], st["x"]) - 5 * st["pour"] + 1.2 * st["y"]) - 0.6) * 5, 0, 1)
        elif scene == 2:  # it wells up from the floor with the bass
            top = -1.0 + 2.3 * min(1.0, 0.12 + 0.35 * st["low"] + 0.35 * st["squeeze"])
            beam = np.clip((top - st["y"]) * 5, 0, 1)
        else:  # quiet: one slow soft shaft climbing
            beam = np.clip((np.cos(2 * np.pi * (down * 0.35 + 0.6 * st["pour"])) - 0.6) * 2.5, 0, 1)
        if s.since < 1.5:
            beam = np.maximum(beam * np.clip((s.since * 5.5 + 1.2 - down) * 4, 0, 1), np.clip(2 - np.abs(down - s.since * 5.5) / 0.3, 0, 1))
        power = (0.30 + 0.52 * storm + 0.16 * st["low"] * drive + 0.25 * hit) * (1 - 0.35 * st["squeeze"] * drive) * hush
        light = c["gold"] if second else c["leaf"]
        rgb += np.outer(gap * beam * power * alive * st["front"], light)
    rgb *= (1 - 0.3 * h.shine) * s.light

    # --- figs: every clear note hangs one on the front, high notes near the roof
    if h.note:
        st["side"] = -st["side"]
        drop = float(np.clip(1 - h.pitch, 0, 1)) * 3.6 + 0.5  # how far along the arm
        if drop < ARM:
            where = (drop, 1.2)
        elif drop < 3 * ARM:
            where = (1.2, 1.2 - (drop - ARM))
        else:
            where = (END - drop, -1.2)
        st["figs"] = st["figs"][-4:] + [[0.0, st["side"] * where[0], where[1]]]
    for i, fig in enumerate(st["figs"]):
        fig[0] += 0.25 * beats if h.on and i == len(st["figs"]) - 1 else beats
        glow = np.exp(-fig[0] / 2.0)
        if glow > 0.04:
            far = np.sqrt(np.square(st["x"] - fig[1]) + np.square(st["y"] - fig[2]) + np.square(st["z"] - 1.2))
            ball = np.clip((0.36 + 0.1 * glow - far) * 9, 0, 1) * glow * alive * s.hero_light
            rgb *= (1 - 0.8 * ball)[:, None]
            rgb += np.outer(ball, c["fig"] * 1.1)
