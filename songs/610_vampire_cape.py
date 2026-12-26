"""A vampire's last hour. One moon-silver edge along the top of the front, and a tall black cape sweeping from post to
post that blots it out: all you see of him is a thin blood-red hem, and on the snare a flick of the lining. At the
drop he throws the cape open, two blood-red wings across both front posts and the roof with hard silver hems, and they
whirl round the frame for eight bars, flung on by each kick and thrown wider by each snare. On the second drop the wings
beat instead, up on the kick and down on the snare, and later he dashes from side to side. All the while a rust line of
dawn creeps along the bottom edge and up the posts, and when it has come far enough he crumbles to ash from the hem up."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Till Dawn", "artist": "Andy C", "bpm": 174.0, "seconds": 249}
SWATCHES = {"moon": "#b9ccff", "blood": "#f00a1c", "fold": "#7a0014", "rust": "#e0641c", "ash": "#9a8f88"}
KNOBS = {"whirl": Knob(1.0, 0.4, 1.8), "folds": Knob(1.0, 0.0, 1.5)}
PADS = {"swirl": Pad("fire", "blood"), "wingbeat": Pad("fire", "fold"), "dash": Pad("fire", "moon")}
TAU = 2 * np.pi


def setup(cube):
    p, at = cube.xyz.astype(np.float32), Place(cube)
    a = np.sort(np.abs(p), axis=1)
    front, back = p[:, 2] > 0.94, p[:, 2] < -0.94
    low = front & (p[:, 1] < -1.0)
    # the way dawn comes: along the bottom from the left, then up the right post
    way = np.where(low, (p[:, 0] + 1.35) / 2.7 * 0.6, np.where(front & (p[:, 0] > 1.25), 0.6 + (p[:, 1] + 1.0) / 2.35 * 0.4, 9.0))
    return {"bass": Hero("bass", 45, 260), "score": Score(), "x": p[:, 0], "y": p[:, 1], "z": p[:, 2],
            "up": at.up.astype(np.float32), "grain": at.grain, "front": front,
            "angle": np.arctan2(p[:, 1], p[:, 0]).astype(np.float32),
            "lag": (0.28 * (1.35 - p[:, 2])).astype(np.float32),  # cloth trails behind towards the back
            "lines": np.where(p[:, 2] > 1.25, 1.0, np.where(p[:, 2] < -1.31, 0.45, 0.0)).astype(np.float32),
            "rim": ((np.hypot(1.34 - a[:, 1], 1.34 - a[:, 2]) < 0.10) & front).astype(np.float32),
            "gain": np.where(front, 1.0, np.where(back, 0.4, 0.8)).astype(np.float32),
            "way": np.where((p[:, 1] < -1.25) | (p[:, 0] > 1.31), way, 9.0).astype(np.float32),
            "edge": ((np.hypot(1.34 - a[:, 1], 1.34 - a[:, 2]) < 0.10) & front & (p[:, 1] > 1.2)).astype(np.float32),
            "throw": np.where(front & (p[:, 1] > 0.94) & (np.abs(p[:, 0]) < 0.94), np.abs(p[:, 0]) / 1.35,
                              np.where(front & (np.abs(p[:, 0]) >= 0.94), 1 + (1.35 - p[:, 1]) / 1.35, 9.0)).astype(np.float32),
            "clock": 0.0, "spin": 0.0, "fling": 0.0, "flare": 0.0, "side": 1, "cx": 0.0, "was": 0.0, "stroke": 0.0, "goal": 1.0, "flick": 0.0,
            "asked": 0.0, "trick": 0, "glide": 0.0, "heard": 0.0, "dash": 9.0}


def render(f, rgb):
    s, c, bass = f.state, f.colour, f.state["bass"]
    sc = s["score"].follow(f, bass)
    ear, beats = sc.ear, f.dt / sc.span
    x, y, up = s["x"], s["y"], s["up"]
    if f.discontinuity:
        s["heard"] = 0.0
    s["clock"] += beats
    s["heard"] += beats * (f.energy > 0.1)
    s["dash"] += beats
    s["asked"] = max(0.0, s["asked"] - beats)
    for i, name in enumerate(PADS):
        if f.pad[name].pressed:
            s["asked"], s["trick"] = 32.0, i
    wild = sc.since < 16 or sc.drops > 0 and sc.storm > 0.42 or s["asked"] > 0
    if s["asked"] <= 0:
        # the swirl for eight bars, then the dash, then the wingbeat. The second drop starts with the wingbeat.
        order = (1, 0, 2) if sc.drops >= 2 and sc.drops % 2 == 0 else (0, 2, 1)
        s["trick"] = order[sc.scene % 3] if sc.since < 900 else 0
    if ear.kick or ear.beat:
        s["fling"] = 1.0
    if ear.snap:
        s["flare"] = 1.0
    if sc.drop:
        s["fling"], s["flare"] = 2.0, 1.6
    if ear.beat:  # the wings go up on a kick, down on a snare, and turn over if it is both or neither
        kick, snare = ear.thump > 0.7, ear.crack > 0.7
        s["goal"] = 1.0 if kick and not snare else -1.0 if snare and not kick else -s["goal"]
    s["fling"] *= np.exp(-beats / 0.40)
    s["flare"] *= np.exp(-beats / 0.55)
    s["flick"] = 1.0 if ear.snap else s["flick"] * np.exp(-beats / 0.22)
    growl = bass.level * f.knob["folds"]

    # --- how far the night has gone ------------------------------------------------------------
    song = f.track
    if song is not None and getattr(song, "duration", None) and getattr(song, "elapsed", None) is not None:
        night = float(np.clip(song.elapsed / song.duration, 0, 1))
    else:
        night = min(0.90, s["heard"] / 720)
    ash = float(np.clip((night - 0.945) / 0.045, 0, 1))

    cloth = np.zeros(len(x), np.float32)                           # 0-1, blood where it's lit
    hem = np.zeros(len(x), np.float32)
    silver = np.zeros(len(x), np.float32)
    if not wild:
        # --- the black cape through the moonlight ----------------------------------------------------
        s["glide"] += beats * (0.5 if sc.drive > 0.5 else 0.125)
        t = s["glide"] % 2.0
        t = t if t < 1 else 2 - t
        t = t * t * (3 - 2 * t)
        cx = -1.12 + 2.24 * t
        silver += s["edge"] * (0.60 + 0.30 * ear.thump * sc.drive)
        half = 0.20 + 0.34 * (1 - up) + 0.05 * growl * np.sin(y * 7 - s["clock"] * 5)
        off = np.abs(x - cx - 0.20 * (1 - up) * np.sin(s["glide"] * np.pi)) - half
        dark = np.clip(0.5 - off * 25, 0, 1)
        silver *= 1 - dark
        flick = np.clip((0.5 * s["flick"] - np.abs(np.abs(off + half) - half) / 1.2) * 12, 0, 1)  # only the turned edge of it
        cloth = dark * flick * 0.55 * s["flick"] * sc.drive * s["front"]
        hem = np.clip(1.6 - np.abs(off) / 0.06, 0, 1) * s["front"] * (0.65 + 0.35 * growl)
        rgb += c["blood"] * (hem * (1 - cloth))[:, None]
        hem = 0
    elif sc.since < 1.5:
        # --- thrown open: across the roof and down both front posts at once ---------------------------------
        reach = 0.9 + 2.4 * min(1.0, sc.since / 0.35)
        cloth = np.clip((reach - s["throw"]) * 14, 0, 1)
        hem = np.clip((0.16 - np.abs(min(reach, 2.84) - s["throw"])) * 25, 0, 1)
        hem = np.maximum(hem, s["edge"] * (0.5 + 0.5 * np.sin(sc.since * 9)) * (reach > 3))
        s["spin"] = 0.0
        s["stroke"] = 1.0
    elif s["trick"] == 0:
        # --- the swirl -------------------------------------------------------------------------------
        way = -1 if sc.drops % 2 else 1
        s["spin"] += beats * TAU * (0.16 + 0.42 * s["fling"]) * f.knob["whirl"]
        back = (s["angle"] * way + s["spin"] - s["lag"]) % np.pi    # two wings: 0 at the leading hem, growing down the cloth
        wide = 1.45 + 0.35 * min(1.0, s["flare"]) + 0.12 * growl * np.sin(8 * s["lag"] + s["clock"] * 6)
        fold = 0.5 + 0.5 * np.cos(back * 11 - 3 * growl)
        cloth = np.clip((wide - back) * 14, 0, 1) * (0.62 + 0.38 * (fold > 0.25)) * s["gain"]
        hem = np.clip((0.26 - back) * 25, 0, 1)
        silver += s["rim"] * 0.8 * min(1.0, s["fling"])          # the moon catches the frame behind him
    elif s["trick"] == 1:
        # --- a bat's wingbeat: up on the kick, down on the snare ------------------------------------------
        s["stroke"] += (s["goal"] - s["stroke"]) * (1 - np.exp(-beats / 0.14))
        reach = np.abs(x)
        scallop = 0.16 * np.abs(np.sin(reach * 5.4 + 0.3))
        top = 0.50 + s["stroke"] * (0.85 + 0.30 * reach / 1.15) - 0.10 * s["lag"]
        thick = 1.45 + 0.30 * s["fling"] + 0.25 * growl
        d = top - y                                               # down from the top of the wing
        fold = 0.5 + 0.5 * np.cos(reach * 16 + d * 5)
        cloth = np.clip(d * 25, 0, 1) * np.clip((thick - scallop - d) * 25, 0, 1) * (0.62 + 0.38 * (fold > 0.22)) * s["gain"]
        hem = np.clip(1.6 - np.abs(d) / 0.10, 0, 1) * s["gain"]
        hem = np.maximum(hem, s["edge"] * np.clip(s["stroke"] * 2 - 1, 0, 1))  # against the roof when they're up
    else:
        # --- the dash: gone from here, there already -----------------------------------------------------------
        if (ear.beat or ear.snap) and s["dash"] > 0.6:
            s["dash"], s["was"], s["side"] = 0.0, s["cx"], -s["side"]
        go = 1 - (1 - min(1.0, s["dash"] / 0.55)) ** 3
        s["cx"] = cx = s["was"] + (1.02 * s["side"] - s["was"]) * go
        slant = 0.35 * s["side"] * (1 - go) * (y + 0.2)
        half = 0.62 + 0.25 * min(1.0, s["flare"]) + 0.10 * (1 - up)
        ahead = (x - slant - cx) * s["side"]
        tail = 1.7 * (1 - go)                                     # cloth streams out behind him
        fold = 0.5 + 0.5 * np.cos(y * 11 + x * 4 - s["clock"] * 5)
        cloth = np.clip((half - ahead) * 25, 0, 1) * np.clip((ahead + half + tail) * 25, 0, 1)
        cloth *= (0.62 + 0.38 * (fold > 0.22)) * s["gain"]
        hem = np.clip(1.6 - np.abs(ahead - half) / 0.07, 0, 1) * s["gain"]
        silver += s["lines"] * (np.abs(x - cx) > 0.9) * 0.45 * (0.4 + 0.6 * ear.thump)

    cloth, hem, silver = np.clip(cloth, 0, 1), np.clip(hem, 0, 1), np.clip(silver, 0, 1)
    glow = 0.82 + 0.18 * max(growl, ear.thump)
    silver *= (1 - cloth) * (1 - hem)
    rgb += c["moon"] * silver[:, None]
    red = c["fold"] * 0.6 + (c["blood"] - c["fold"] * 0.6) * cloth[:, None]
    rgb += red * (cloth * (1 - hem) * glow)[:, None]
    rgb *= sc.light
    rgb += c["moon"] * (hem * sc.hero_light)[:, None] if wild else 0

    # --- dawn --------------------------------------------------------------------------------------------
    lit = np.clip((0.04 + night * 1.0 - s["way"]) * 40, 0, 1)
    rgb *= (1 - lit)[:, None]
    rgb += c["rust"] * (lit * (0.45 + 0.35 * night + 0.15 * ear.thump))[:, None]
    if ash > 0:                                                   # it has touched him
        gone = np.clip((ash * 1.45 - up - 0.35 * s["grain"]) * 12, 0, 1) * (1 - lit)
        edge = gone * (1 - gone) * 4
        fleck = (s["grain"] * 9 + up * 1.5 - s["clock"] * 0.25) % 1.0 < 0.10
        rgb *= (1 - gone)[:, None]
        rgb += c["rust"] * edge[:, None] + c["ash"] * (gone * fleck * 0.55)[:, None]
    np.clip(rgb, 0, 1, out=rgb)
    f.light("swirl", c["blood"], 0.4 + 0.6 * min(1.0, s["fling"]))
    f.light("dash", c["moon"], 0.4 + 0.6 * min(1.0, s["flare"]))
