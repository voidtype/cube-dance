"""One zip down the front. In the verses the cube is black fabric: big silver teeth down the near front post and a bright
slider that the voice teases down a notch at a time. It stops, slips back up, tries again, and where it has been the teeth
part with a sliver of burgundy lining between. The rest of the front hangs in slow, dim satin folds that swell with the
bass. At the drop the zip is already open: hot satin peels both ways over the front face, from post to post, its folds
rippling and its toothed edges flapping with the kick. Then the skirt sways, two zips tease each other from the two front
posts, and the whole dress drops to the floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 0  # already facing the crowd: the zip is made for the near front post
SONG = {"title": "SexyBack (feat. Timbaland)", "artist": "Justin Timberlake, Timbaland", "bpm": 117.01, "seconds": 242}
SWATCHES = {"silver": "#dfe8ff", "slider": "#ffffff", "satin": "#d0001f", "sheen": "#ff2a5c"}
KNOBS = {"zip": Knob(1.0, 0.3, 1.4), "satin": Knob(1.0, 0.2, 1.4)}
PADS = {"unzip": Pad("hold", "satin"), "tug": Pad("fire", "silver")}
FOLDS = 14


def setup(cube):
    at = Place(cube)
    y = at.y.astype(np.float32)
    # Round the cube from the near front post: 0 there, 0.5 at the other front post, -0.5 on the right, 1 (or -1) behind
    near = (np.arctan2(1.0, 1.0) / (2 * np.pi)) % 1.0
    round_ = ((at.around - near + 0.5) % 1.0 - 0.5) * 2
    face = at.z > 0.70
    return {"hang": np.flatnonzero(face & ~at.post & (np.abs(y) > 0.93) & (np.abs(round_) > 0.09)),
            "worth": np.where(face, 1.0, 0.55).astype(np.float32),
            "hero": Hero("voice", 260, 1500), "score": Score(), "y": y, "round": round_.astype(np.float32),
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
    if s.drop or f.pad["unzip"].pressed:  # no waiting for the slider: it's open on the beat
        st["run"], st["ys"], st["peel"], st["flap"] = 0.0, -1.5, 0.50, 1.0
    st["run"] += beats
    if open_:
        st["ys"] = max(-1.5, st["ys"] - beats * 2.6)
        st["goal"] = 0.92
    slider = float(st["ys"])

    # --- which seam, and how far it has come open -------------------------------------------------
    st["twirl"] = 0.12 * float(np.sin(np.pi * clock / 4)) if scene == 1 else st["twirl"] * float(np.exp(-dt / (0.8 * span)))
    rel, want = round_ - st["twirl"], 0.50
    if not open_ and act == 3 and int(clock // 16) % 2:  # the other front post has one too
        rel = round_ - 0.5
    if scene == 2:  # two zips on the two front posts, one opens as the other closes
        first = round_ < 0.25
        rel = np.where(first, round_, round_ - 0.5)
        sway = 0.5 + 0.5 * float(np.cos(np.pi * clock / 2))
        width = np.where(first, 0.12 + 0.30 * sway, 0.42 - 0.30 * sway)
        want = 0.3
    ready = open_ and slider < 0.35 or scene > 0
    st["peel"] += ((want if ready else 0.0) - st["peel"]) * (1 - float(np.exp(-dt / ((0.55 if ready else 0.25) * span))))
    side = np.where(rel < 0, -1.7 * rel, rel)  # it peels furthest across the front face
    part = np.clip((y - slider) * 0.17, 0, None)  # the V above the slider
    if scene == 2:
        part = np.maximum(part, width.astype(np.float32))
    else:
        loose = 0.09 * st["flap"] * (0.4 + 0.6 * (y + 1) / 2) if open_ else 0.0
        part = np.maximum(part, float(st["peel"]) + loose * min(1.0, st["peel"] * 4))
    if scene == 3:  # the dress falls: everything above the hem line is bare lining
        level = 1.05 - 2.2 * float(np.clip((clock % 8) / 4, 0, 1)) ** 2
        bare = ((y > level) | (y < -0.93)) & (np.abs(round_) < 0.6)
        edge = np.clip(1.5 - np.abs(y - level) / 0.07, 0, 1) * (np.abs(round_) < 0.6)
    else:
        bare = (side < part) & (y > slider)
        edge = np.clip(1.5 - np.abs(side - part) / 0.032, 0, 1) * (y > slider) * (part > 0.03)

    # --- the lining: satin in hard folds, that sways ----------------------------------------------------
    fold = rel * FOLDS / 2 + 0.35 * np.sin(2.2 * y + np.pi * clock / 4).astype(np.float32)
    number = np.floor(fold)
    lit = (fold - number) < 0.55
    post = st["post"] & (side < 0.2)
    worth = st["worth"]
    if open_:
        depth = (0.62 + 0.30 * ear.rumble + 0.25 * st["flap"]) * alive * f.knob["satin"]
        # Each word catches the light on another fold
        which = (st["notes"] * 3) % 7 - 3
        shine = (np.abs(number - which) < 0.5) | (np.abs(number + which + 1) < 0.5)
        sheen = lit * (worth * float((0.30 + 0.22 * st["flap"]) * alive) + shine * float((0.10 + 0.8 * st["gleam"]) * alive * s.hero_light))
        satin = np.where(lit | post, np.float32(1.0), np.float32(0.38)) * worth * float(depth)
        i = np.flatnonzero(bare)
        rgb[i] += np.stack((satin[i], sheen[i]), 1).astype(np.float32) @ np.stack((c["satin"], c["sheen"])).astype(np.float32)
    else:
        rgb += c["satin"] * (bare * (lit | post) * float(0.6 * alive * f.knob["satin"]))[:, None].astype(np.float32)
        # The dress hangs down the rest of the front in slow folds, and breathes with the bass
        hang = st["hang"]
        wave = np.sin(2 * np.pi * (3.2 * round_[hang] - clock / 16) + 0.8 * np.sin(np.pi * clock / 16 + y[hang]))
        swell = (0.10 + 0.34 * ear.rumble) * alive * f.knob["satin"]
        rgb[hang] += c["satin"] * (np.clip(wave * 1.6 + 0.35, 0, 1) * float(swell))[:, None].astype(np.float32)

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
    teeth = edge * dash * np.float32(0.95 * bright)
    seam = (side < 0.2) & st["post"]
    if slider > -1.4:
        shut = seam & (y < slider) & (st["tooth"] % 2 == (rel > 0))
        teeth = np.maximum(teeth, shut * np.float32((0.42 + 0.25 * st["gleam"]) * bright))
    i = np.flatnonzero(teeth > 0.004)
    rgb[i] += c["silver"] * teeth[i, None]
    if slider > -1.1:
        size = 0.11 + 0.05 * st["gleam"]
        pull = seam & (np.abs(y - slider) < size)
        run = seam & (y > slider) & (y < slider + 0.8) & (st["run"] < 1.5)
        rgb *= 1 - 0.95 * pull[:, None]
        rgb += c["slider"] * (pull * (1.0 + 0.3 * st["gleam"]) * bright)[:, None].astype(np.float32)
        rgb += c["sheen"] * (run * 0.9 * bright)[:, None].astype(np.float32)
    f.light("unzip", c["sheen"] if open_ else c["satin"], 0.4 + 0.6 * st["gleam"])
