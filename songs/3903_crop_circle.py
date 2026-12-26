"""A crop circle pressed into a field after midnight. Silver-green stems stand along the ground, each one a dot
at its root, and the tall grass on the posts sways side to side like arms at a show. Something with no lights
leans on them: every syllable folds one stem flat, so a dot becomes a long dash, round the square one way and
then a second ring inside it the other way. Its shadow goes round with it.

At the drop every flattened stem fills violet from the root, and the whole figure lifts off the ground, up the
posts, and hangs under the sky nodding its front edge on the beat. Then it sits between two copies, rocks from
side to side, and turns head over heels. The second drop starts with the turning. Verses go back to the field."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "ATLiens", "artist": "OutKast", "bpm": 97.03, "seconds": 230}
SWATCHES = {"stem": "#8fe8a4", "moon": "#e4ffe6", "violet": "#7a1cff", "lilac": "#d9a8ff"}
CELLS = 9  # stems on each side of the field


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # how far round the square each light is, 0 to 4
    q = np.where((x >= np.abs(z)), (z + 1) / 2, np.where(z >= np.abs(x), 1 + (1 - x) / 2,
                 np.where(-x >= np.abs(z), 2 + (1 - z) / 2, 3 + (x + 1) / 2))) % 4.0
    axis = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    ground = np.flatnonzero((axis != 1) & (y < 0))
    # The strips nearer the outside are the first ring, those further in the second
    out = np.maximum(np.abs(x), np.abs(z)) - 0.5 * y
    mean = np.bincount(at.run, out) / np.maximum(1, np.bincount(at.run))
    mine = mean[at.run[ground]]
    inner = (mine < np.median(mine)).astype(int)
    cell = (q * CELLS).astype(int) % (4 * CELLS)
    local = (q * CELLS) % 1.0
    grass = np.flatnonzero((axis == 1) & (y < 0.35))
    return {"at": at, "hero": Hero("voice", 330, 1300), "score": Score(), "ground": ground, "ring": inner,
            "cell": cell, "local": local.astype(np.float32), "q": q, "grass": grass, "post": axis == 1,
            "fold": np.zeros((2, 4 * CELLS)), "bent": np.zeros((2, 4 * CELLS), bool), "flash": np.zeros((2, 4 * CELLS)),
            "next": 0, "head": 0.0, "sway": 0.0, "up": False, "nod": 0.0, "turn": 0.0, "goal": 0.0, "way": 1}


def figure(S, height, lean_z, lean_x, thick):
    """The lifted figure is a thin sheet. Where the frame cuts it, 0 to 1 with hard sides."""
    at = S["at"]
    gap = np.abs(at.y - height - lean_z * at.z - lean_x * at.x)
    return np.clip((thick - gap) / 0.03, 0, 1)


def render(f, rgb):
    S, c, at = f.state, f.colour, f.state["at"]
    h = S["hero"]
    s = S["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    song = f.track if f.track and f.track.phrase else None
    if f.discontinuity:
        S["bent"][:], S["fold"][:], S["flash"][:] = False, 0, 0
        S["next"], S["up"] = 0, False
    was = S["up"]
    if s.drop:
        S["up"] = True
        S["turn"] = S["goal"] = 0.0
    elif S["up"]:
        S["up"] = s.since < 16 or (song.phrase.kind == "chorus" if song else s.since < 128 and s.drive > 0.3)
    if was and not S["up"]:  # the field has grown back, and this time it's pressed the other way
        S["bent"][:], S["next"], S["way"] = False, 0, -S["way"]

    S["sway"] += beats * np.pi / 2  # over and back in a bar
    lean = np.sin(S["sway"])
    many = 4 * CELLS
    S["flash"] *= np.exp(-beats / 0.9)
    if h.note:
        ring, k = divmod(S["next"], many)
        k = k if (ring == 0) == (S["way"] > 0) else many - 1 - k
        S["bent"][ring, k] = True
        S["flash"][ring, k] = 1.0
        S["next"] = (S["next"] + 1) % (2 * many)
        S["head"] = (k + 0.5) / CELLS
    S["fold"] += (S["bent"] - S["fold"]) * (1 - np.exp(-beats / (0.30 if not S["up"] else 0.1)))

    ground, ring = S["ground"], S["ring"]
    cell, local = S["cell"][ground], S["local"][ground]
    if not S["up"]:
        flat, flash = S["fold"][ring, cell], S["flash"][ring, cell]
        cw = (ring == 0) == (S["way"] > 0)
        v = np.where(cw, local, 1 - local)
        root = 0.12 + 0.20 * (1 + lean * np.where(cw, 1, -1)) * (1 - flat)
        dash = (v > root - 0.01) & (v < root + 0.17 + 0.66 * flat)
        away = np.abs((S["q"][ground] - S["head"] + 2) % 4 - 2)
        shadow = 1 - 0.85 * (away < 0.42) * h.shine
        glow = (0.17 + 0.20 * flat + 0.12 * ear.thump) * shadow
        rgb[ground] += c["stem"] * (dash * glow * alive)[:, None]
        # Tall grass on the posts: the left side reaches up, then the right
        grass = S["grass"]
        tip = -0.62 + 0.34 * at.lane[grass] + 0.30 * lean * at.x[grass]
        blade = (at.y[grass] < tip) & (at.y[grass] > tip - 0.42)
        rgb[grass] += c["stem"] * (blade * (0.20 + 0.12 * ear.rumble) * alive)[:, None]
        rgb *= s.light
        rgb[ground] += c["moon"] * (dash * flash * (0.65 + 0.55 * h.level) * s.hero_light)[:, None]
        return

    # --- the figure is lit, and lifts ------------------------------------------------------
    since = s.since
    if since < 1.3:  # every stem fills from the root
        v = np.where((ring == 0) == (S["way"] > 0), local, 1 - local)
        full = (v > 0.08) & (v < 0.08 + 0.84 * min(1.0, since / 0.45 + 0.35))
        rgb[ground] += c["violet"] * full[:, None] * 1.0 + c["lilac"] * (full * 0.7 * np.exp(-since / 0.6))[:, None]
        return
    if ear.beat:
        S["goal"] += 1
    S["turn"] += (S["goal"] - S["turn"]) * (1 - np.exp(-beats / 0.28))
    S["nod"] += ((1.0 if int(S["goal"]) % 2 else 0.0) - S["nod"]) * (1 - np.exp(-beats / 0.22))
    rise = np.clip((since - 1.3) / 3.2, 0, 1)
    rise = rise * rise * (3 - 2 * rise)
    scene = (s.scene + (2 if s.drops % 2 == 0 else 0)) % 4
    second = 0.0
    if since < 4.6:
        lit = figure(S, -0.97 + (0.97 if scene == 2 else 1.92) * rise, 0, 0, 0.17)
    elif scene == 0:  # hangs there, nodding its front edge
        dip = 0.34 * S["nod"]
        lit = figure(S, 0.95 - dip, -dip, 0, 0.16)
    elif scene == 1:  # one above, one below, passing each other every bar
        away = 0.95 * np.cos(np.pi / 4 * S["turn"])
        lit, second = figure(S, away, 0, 0, 0.11), figure(S, -away, 0, 0, 0.11)
    elif scene == 2:  # head over heels, an eighth of a turn a beat
        a = np.pi / 8 * S["turn"]
        gap = np.abs(at.y * np.cos(a) + at.z * np.sin(a) - 0.0)
        lit = np.clip((0.15 - gap) / 0.03, 0, 1)
        ends = np.abs(np.abs(at.y * np.cos(a) + at.z * np.sin(a)) - 0.95)
        second = np.clip((0.07 - ends) / 0.03, 0, 1)
    else:  # wave it from side to side
        lit = figure(S, 0.30, 0, 0.62 * np.cos(np.pi / 2 * S["turn"]), 0.13)
    # The stems are still there in it, turning slowly with the swirl
    v = (S["q"] * CELLS + 0.25 * S["turn"]) % 1.0
    stems = np.where(S["post"], 1.0, (v < 0.72) * 1.0)
    glow = 0.85 + 0.35 * ear.thump
    rgb += (c["violet"] + c["lilac"] * (0.12 + 0.3 * ear.thump)) * (lit * stems * glow)[:, None]
    if np.ndim(second):
        rgb += c["stem"] * (second * stems * 0.55)[:, None]
    # the marks it left on the ground
    rgb[ground] += c["stem"] * (((local > 0.1) & (local < 0.3)) * 0.10)[:, None]
    rgb *= s.light
    # Each syllable lights the next few stems of the figure
    flash = S["flash"].max(axis=0)
    hot = np.maximum(np.maximum(flash, np.roll(flash, many // 2)), 0)[S["cell"]]
    body = np.maximum(lit, second)
    rgb += c["lilac"] * (body * stems * hot * (0.6 + 0.5 * h.level) * s.hero_light)[:, None]
