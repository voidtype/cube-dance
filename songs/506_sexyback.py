"""One zip up the back. In the verses the cube is black fabric: silver teeth down the single rear post and a bright slider
that the voice teases down a notch at a time. It stops, slips back up, tries again, and where it has been the teeth part along
the top rails with a sliver of burgundy lining between. At the drop it runs all the way in one beat and the fabric peels
open left and right on hot satin, its toothed edges ending on the two side posts and flapping with the kick. Then the
skirt twirls, two zips tease each other from opposite corners, and the whole dress drops to the floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "SexyBack (feat. Timbaland)", "artist": "Justin Timberlake, Timbaland", "bpm": 117.01, "seconds": 242}
SWATCHES = {"silver": "#dfe8ff", "slider": "#ffffff", "satin": "#a0001e", "sheen": "#ff2a5c"}
KNOBS = {"zip": Knob(1.0, 0.3, 1.4), "satin": Knob(1.0, 0.2, 1.4)}
PADS = {"unzip": Pad("hold", "satin"), "tug": Pad("fire", "silver")}
FOLDS = 14


def setup(cube):
    at = Place(cube)
    y = at.y.astype(np.float32)
    # Round the cube from the rear post: 0 there, 0.5 at the side posts, 1 (or -1) at the front one
    rear = (np.arctan2(-1.0, 1.0) / (2 * np.pi)) % 1.0
    round_ = ((at.around - rear + 0.5) % 1.0 - 0.5) * 2
    return {"hero": Hero("voice", 260, 1500), "score": Score(), "y": y, "round": round_.astype(np.float32),
            "post": at.post | at.corner, "hem": np.flatnonzero(y < -0.93), "tooth": np.floor(y * 8).astype(int),
            "ys": 0.92, "goal": 0.92, "gleam": 0.0, "peel": 0.0, "clock": 0.0, "notes": 0, "fold": 0.0, "flap": 0.0,
            "twirl": 0.0, "stitch": 0, "run": 99.0, "bar": 0}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, a, span = s.ear, f.audio, s.span
    beats = dt / span
    if f.discontinuity:
        st["ys"] = st["goal"] = 0.92
        st["peel"], st["run"] = 0.0, 99.0
    alive = float(min(1.0, 4 * f.energy))
    open_ = s.storm > 0.6 or f.pad["unzip"].held
    calm = s.drive < 0.5
    y, round_ = st["y"], st["round"]
    st["clock"] += beats
    if a.bpm:
        st["clock"] += ((a.beat - st["clock"] + 0.5) % 1 - 0.5) * min(1.0, 6 * dt)
    clock = float(st["clock"])
    act = (s.opened // 32) % 4
    scene = (s.scene + (s.drops > 1)) % 4 if open_ else -1

    # --- the voice tugs the slider ------------------------------------------------------------
    tug = h.note or f.pad["tug"].pressed
    st["gleam"] *= float(np.exp(-dt / (0.4 * span)))
    st["flap"] *= float(np.exp(-dt / (0.5 * span)))
    if ear.kick:
        st["flap"], st["stitch"] = 1.0, st["stitch"] + 1
    if tug:
        st["gleam"], st["notes"] = 1.0, st["notes"] + 1
    where = clock % 16
    lowest = (0.25, -0.05, -0.25, -0.45)[act]
    if not open_:
        if tug and where < 11:
            st["goal"] = max(lowest, st["goal"] - 0.17)
        if where >= 12:  # and it slips
            st["goal"] = 0.92
        quick = 0.05 if st["goal"] < st["ys"] else 0.35
        st["ys"] += (st["goal"] - st["ys"]) * (1 - float(np.exp(-dt / quick)))
    if s.drop or f.pad["unzip"].pressed:
        st["run"] = 0.0
    st["run"] += beats
    if open_:
        st["ys"] = max(-1.25, st["ys"] - beats * 2.6)
        st["goal"] = 0.92
    slider = float(st["ys"])

    # --- which seam, and how far it has come open -------------------------------------------------
    if scene == 1:
        st["twirl"] += beats / 8  # once round in 16 beats
        rel = (round_ - st["twirl"] + 1) % 2 - 1
        want = 0.36
    else:
        st["twirl"] *= float(np.exp(-dt / (0.8 * span)))
        rel, want = round_, 0.47
    if not open_ and act == 3 and int(clock // 16) % 2:  # the front of the dress has one too
        rel = (round_ + 2) % 2 - 1
    if scene == 2:  # two zips, front and rear, one opens as the other closes
        rear = np.abs(round_) < 0.5
        rel = np.where(rear, round_, (round_ + 2) % 2 - 1)
        sway = 0.5 + 0.5 * float(np.cos(np.pi * clock / 2))
        width = np.where(rear, 0.10 + 0.32 * sway, 0.42 - 0.32 * sway)
        want = 0.3
    ready = open_ and slider < 0.35 or scene > 0
    st["peel"] += ((want if ready else 0.0) - st["peel"]) * (1 - float(np.exp(-dt / ((0.55 if ready else 0.25) * span))))
    side = np.abs(rel)
    part = np.clip((y - slider) * 0.17, 0, None)  # the V above the slider
    if scene == 2:
        part = np.maximum(part, width.astype(np.float32))
    else:
        loose = 0.09 * st["flap"] * (0.4 + 0.6 * (y + 1) / 2) if open_ else 0.0
        part = np.maximum(part, float(st["peel"]) + loose * min(1.0, st["peel"] * 4))
    if scene == 3:  # the dress falls: everything above the hem line is bare lining
        level = 1.05 - 2.2 * float(np.clip((clock % 8) / 4, 0, 1)) ** 2
        bare = y > level
        edge = np.clip(1.5 - np.abs(y - level) / 0.07, 0, 1)
    else:
        bare = (side < part) & (y > slider)
        edge = np.clip(1.5 - np.abs(side - part) / 0.032, 0, 1) * (y > slider) * (part > 0.03)

    # --- the lining: satin in hard folds, that sways ----------------------------------------------------
    fold = rel * FOLDS / 2 + 0.35 * np.sin(2.2 * y + np.pi * clock / 4).astype(np.float32)
    number = np.floor(fold)
    lit = (fold - number) < 0.55
    post = st["post"] & (side < 0.08)
    satin = bare & (lit | post)
    depth = 0.75 + 0.35 * (ear.rumble if open_ else 0.3)
    rgb += c["satin"] * (satin * float(depth * alive * f.knob["satin"]))[:, None].astype(np.float32)
    # Each word catches the light on another fold
    if open_:
        which = (st["notes"] * 3) % 7 - 3
        shine = bare & lit & (np.abs(number - which) < 0.5)
        shine2 = bare & lit & (np.abs(number + which + 1) < 0.5)
        glow = float((0.25 + 1.0 * st["gleam"]) * alive * s.hero_light)
        rgb += c["sheen"] * ((shine | shine2) * glow)[:, None].astype(np.float32)

    # --- running stitches along the hem, one on with each kick --------------------------------------------
    if not open_ and act >= 1 and not calm:
        hem = st["hem"]
        thread = ((round_[hem] * 12 + st["stitch"] / 4) % 1.0) < 0.25
        rgb[hem] += c["silver"] * (thread * float((0.10 + 0.35 * st["flap"]) * alive))[:, None].astype(np.float32)

    rgb *= s.light

    # --- the teeth and the slider --------------------------------------------------------------------------
    bright = float(alive * f.knob["zip"] * s.hero_light)
    if scene == 3:
        dash = np.floor(round_ * 28) % 2 == 0
    else:
        dash = np.where(st["post"], st["tooth"] % 2 == (rel > 0), True)
    rgb += c["silver"] * (edge * dash * 0.95 * bright)[:, None].astype(np.float32)
    seam = (side < 0.08) & st["post"]
    shut = seam & (y < slider) & (st["tooth"] % 2 == (rel > 0))
    rgb += c["silver"] * (shut * (0.24 + 0.16 * st["gleam"]) * bright)[:, None].astype(np.float32)
    if slider > -1.1:
        size = 0.11 + 0.05 * st["gleam"]
        pull = seam & (np.abs(y - slider) < size)
        run = seam & (y > slider) & (y < slider + 0.8) & (st["run"] < 1.5)
        rgb *= 1 - 0.95 * pull[:, None]
        rgb += c["slider"] * (pull * (1.0 + 0.3 * st["gleam"]) * bright)[:, None].astype(np.float32)
        rgb += c["sheen"] * (run * 0.9 * bright)[:, None].astype(np.float32)
    f.light("unzip", c["sheen"] if open_ else c["satin"], 0.4 + 0.6 * st["gleam"])
