"""A child who keeps asking why. Each sung phrase drops a lemon question mark from the roof: the hook curls along
a top edge, round the corner and halfway down a post, then its dot lands underneath and bounces on every syllable.
It waits, gets no answer and is pulled back up. The intro is chalk hopscotch on the floor. At the drop hooks hang
from all four posts at once, link into chains, and two swings fly through the cube against each other, up past the
roof line. Then hopscotch at full size, a carousel and a turning skipping rope. In the breakdown one empty swing
creaks at night; in the last drops the answer comes back as exclamation marks."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Supermode - Tell Me Why (1991 Remix)", "artist": "", "bpm": 174.0, "seconds": 197}
SWATCHES = {"lemon": "#ffe600", "sky": "#1fa8ff", "gum": "#ff3d9a", "chalk": "#e8f1ff", "dusk": "#2430b8"}
KNOBS = {"swing": Knob(1.0, 0.3, 1.4)}
PADS = {"why": Pad("fire", "lemon"), "because": Pad("fire", "gum")}
TOPS = (7, 2, 6, 3)  # the roof corners a question can hang from
HOP = ((1,), (2,), (3, 4), (5,), (6, 7), (8,), (6, 7), (5,))  # one foot, one foot, both feet


def setup(cube):
    at = Place(cube)
    x, y, z = cube.xyz.T.astype(np.float32)
    marks = []
    for top in TOPS:
        for d in (4, 1):  # the hook can curl either way
            idx, along = cube.route(top, top ^ d)
            k = along < 0.52
            post, down = cube.route(top, top ^ 2)
            j = down < 0.60
            bar = np.zeros(cube.n, bool)
            bar[post[down < 0.70]] = True
            path = np.full(cube.n, 9.0, np.float32)  # 0 at the tip of the hook, about 1.2 at its foot
            path[post[j]] = 0.62 + down[j]
            path[idx[k]] = np.minimum(path[idx[k]], 0.62 - along[k])
            path[cube.corner[top]] = 0.62
            col = np.full(cube.n, 9.0, np.float32)  # height above the floor, on this post only
            col[post] = 1 - down
            near = np.flatnonzero((path < 1.3) | (col < 0.45) | bar)  # the lights this mark uses
            marks.append((near, path[near], col[near], bar[near]))
    # The truss has outer and inner rails: a chain's links use them in turn
    a = np.sort(np.abs(cube.xyz), axis=1)
    link = (a[:, 1] + a[:, 2]) > 2.45
    side = np.clip(np.where(np.abs(x) > np.abs(z), z, x) / 2.6 + 0.5, 0, 1)
    face = np.where(np.abs(x) > np.abs(z), np.where(x > 0, 0, 2), np.where(z > 0, 1, 3))
    return {"hero": Hero("voice", 350, 1400), "score": Score(), "at": at, "marks": marks, "x": x, "y": y, "z": z, "link": link,
            "square": (side * 4).astype(int) % 4 + 4 * (face % 2), "seam": np.abs((side * 4 + 0.5) % 1 - 0.5), "asks": [], "gap": 9.0, "n": 0,
            "bounce": 0.0, "clock": 0.0, "hung": 99.0, "hop": 0, "hopped": 9.0, "storm": 0.0, "on": False, "carousel": 0.0}


def _plane(q, angle, half):
    """The sheet a swing makes, hinged along the middle of the roof."""
    y, z = 1.32 - q["y"], q["z"]
    a, b = np.sin(angle), np.cos(angle)
    return np.clip(1.5 - np.abs(z * b - y * a) / half, 0, 1) * (z * a + y * b > -0.05)


def render(f, rgb):
    q, c = f.state, f.colour
    h, at, y = q["hero"], q["at"], q["y"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q["asks"].clear()
        q.update(hung=99.0, storm=0.0, on=False, gap=9.0)
    alive = min(1.0, 0.3 + 2.5 * f.energy)
    heard = ear.drive if s.drops else 0.0
    q["storm"] = 1.0 if s.drop else q["storm"] + (heard - q["storm"]) * (1 - np.exp(-beats / (2 if heard > q["storm"] else 6)))
    q["on"] = s.drop or bool(s.drops) and (q["storm"] > 0.25 if q["on"] else q["storm"] > 0.8 and s.drive > 0.8 and s.togo > 32)
    wild = q["on"]
    answer = s.drops >= 2 and wild
    scene = ((0, 1, 2, 3), (3, 2, 0, 1))[s.drops % 2 == 0][s.scene % 4] if wild else -1
    night = float(np.clip(s.calm / 6, 0, 1)) if s.drops and not wild else 0.0
    if s.drop:
        q["hung"], q["clock"] = 0.0, 0.0
    q["hung"] += beats
    q["clock"] += beats
    q["gap"] += beats
    q["hopped"] += beats
    hung, clock = q["hung"], q["clock"]
    low, high = (y < -0.95) & ~at.post, (y > 0.95) & ~at.post
    duo = np.where(q["x"] > 0, 1.0, 0.0)[:, None]
    pair = c["sky"] * duo + c["gum"] * (1 - duo)

    # --- hopscotch: chalk squares, one foot, one foot, both feet
    if ear.beat:
        q["hop"], q["hopped"] = q["hop"] + 1, 0.0
    if scene in (-1, 1) and night < 0.9:
        feet = np.isin(q["square"] + 1, HOP[q["hop"] % 8])
        last = np.isin(q["square"] + 1, HOP[(q["hop"] - 1) % 8])
        lines = (q["seam"] < 0.045) & (low | (high if scene == 1 else False))
        rgb += c["chalk"] * (lines * (0.30 if scene == -1 else 0.45) * alive * (1 - night))[:, None]
        soft = np.exp(-q["hopped"] / 1.2)
        where = low if scene == -1 else low | high
        tone = c["chalk"] if scene == -1 else pair
        rgb += tone * (where * (q["seam"] > 0.10) * (feet * (0.3 + 0.6 * soft) + last * 0.25 * soft) * alive * (1 - night))[:, None]
        if scene == 1:  # the jumper goes up a post and comes down on the beat
            up = -1.3 + 2.4 * 4 * (clock % 1) * (1 - clock % 1) * 0.8
            q4 = (q["hop"] * 3) % 4
            on = at.post & ((at.quarter == q4) | (at.quarter == (q4 + 2) % 4)) & (np.abs(y - up) < 0.16)
            rgb += c["lemon"] * (on * 0.9)[:, None]

    # --- chains: hooks on all four posts, linked, sliding with the swing
    sway = np.sin(TAU * clock / 8)
    if scene == 0:
        fall = np.clip((hung * 2.2 - (1.35 - y)) * 6, 0, 1)
        slide = (y * 3.2 + 0.5 * sway * f.knob["swing"]) % 1.0
        links = np.where(q["link"], slide < 0.40, (slide > 0.5) & (slide < 0.9))
        rgb += c["lemon"] * (at.post * links * fall * (0.34 + 0.22 * ear.thump))[:, None]
        hooks = ((q["seam"] < 0.10) & high) * min(1.0, hung * 2)
        rgb += c["lemon"] * (hooks * 0.6)[:, None]
    # --- two swings, against each other. They go higher as the drop goes on.
    if scene == 0 or hung < 8:
        big = min(1.0, 0.62 + hung / 40) * f.knob["swing"]
        for half, way, name in ((q["x"] > 0, 1, "sky"), (q["x"] <= 0, -1, "gum")):
            now = 1.75 * big * way * np.sin(TAU * (clock + 1) / 8)
            was = 1.75 * big * way * np.sin(TAU * (clock + 0.55) / 8)
            seat = _plane(q, now, 0.17)
            trail = _plane(q, was, 0.10) * (1 - seat)
            rgb += c[name] * ((seat * 1.25 + trail * 0.4) * half)[:, None]

    # --- a carousel: striped canopy going round, horses rising and falling on the posts
    if scene == 2:
        q["carousel"] += beats / 16
        stripe = ((at.around + q["carousel"]) * 6 % 1.0)
        rgb += c["gum"] * (high * (stripe < 0.42) * 0.85)[:, None] + c["sky"] * (high * (stripe > 0.62) * (stripe < 0.86) * 0.8)[:, None]
        rgb += c["sky"] * (low * (stripe < 0.16) * 0.7)[:, None]
        horse = 0.55 * np.sin(TAU * (clock / 4 + at.quarter / 4)) - 0.1
        rgb += pair * (at.post * (np.abs(y - horse) < 0.24) * (0.8 + 0.4 * ear.thump))[:, None]
        rgb += c["chalk"] * (at.post * q["link"] * (np.abs(y - horse) >= 0.24) * 0.10)[:, None]

    # --- a skipping rope that slaps the floor every second beat
    if scene == 3:
        turn = np.pi * (clock + 1) - np.pi / 2
        a, b = np.cos(turn), np.sin(turn)
        ahead = q["z"] * a + y * b
        off = np.abs(q["z"] * b - y * a)
        rope = np.clip(1.5 - off / 0.10, 0, 1) * (ahead > 0)
        blur = np.clip((q["z"] * b - y * a) * 1.0, 0, 1) * (ahead > 0) * (off < 0.8) * (1 - off / 0.8)
        rgb += pair * (rope * 1.2 + blur * 0.55)[:, None]
        slap = np.exp(-(clock % 2) * 2.2)
        rgb += c["chalk"] * (low * q["link"] * (slap * 0.6))[:, None]
        rgb += c["chalk"] * (((q["seam"] < 0.05) & high) * 0.4)[:, None]

    # --- night: one empty swing creaks
    if night > 0.02:
        idle = 0.42 * np.sin(TAU * clock / 16)
        rgb += c["sky"] * (_plane(q, idle, 0.10) * (q["x"] > 0) * 0.75 * night)[:, None]
        rgb += c["dusk"] * ((high * 0.35 + at.post * (y > 0.2) * np.clip((y - 0.2) / 1.1, 0, 1) * 0.35) * q["link"] * night * alive)[:, None]

    rgb *= (1 - 0.5 * h.shine) * s.light

    # --- the hero: why?
    q["bounce"] *= np.exp(-beats / 0.45)
    wait = 1.5 if wild else 3.5
    if h.note or f.pad["why"].pressed or f.pad["because"].pressed:
        q["bounce"] = 1.0
        if q["gap"] > wait or f.pad["why"].pressed or f.pad["because"].pressed:
            q["gap"], q["n"] = 0.0, q["n"] + 1
            spot = (q["n"] * 3) % 8 if q["n"] % 4 else 0
            shout = f.pad["because"].pressed or answer and q["n"] % 2 == 0
            q["asks"] = q["asks"][-1:] + [[0.0, spot, shout]]
    if s.drop:
        q["asks"] = [[0.35, i, s.drops >= 2] for i in (0, 3, 5, 6)]  # one on every post
    stay = 3.0 if wild else 6.0
    for n, ask in enumerate(q["asks"]):
        ask[0] += beats
        if h.on and n == len(q["asks"]) - 1 and ask[0] > 2:
            ask[0] = min(ask[0], 2.5)  # it hangs there for as long as the voice does
        if n < len(q["asks"]) - 1 and s.since > 4:
            ask[0] = max(ask[0], stay)  # a new question pulls the last one up
        t, (near, path, col, bar) = ask[0], q["marks"][ask[1]]
        gone = np.clip((t - stay) / 1.5, 0, 1)
        drawn = (path < 1.25 * min(1.0, t / 0.7)) & (path < 1.25 * (1 - gone))
        shape = bar & (1 - col < 0.7 * min(1.0, t / 0.4)) & (1 - col < 0.7 * (1 - gone)) if ask[2] else drawn
        dim = 1.0 if n == len(q["asks"]) - 1 or s.since < 4 else 0.45
        level = (0.75 + 0.45 * h.level) * dim * s.hero_light
        tone = c["gum"] if ask[2] else c["lemon"]
        rgb[near] *= 0.15 + 0.85 * gone  # dark round it, so it reads
        rgb[near] += tone * (shape * level)[:, None]
        if t > 0.7:  # the dot falls out of it, lands, and bounces
            land = 0.42 * max(0.0, 1 - (t - 0.7) / 0.5) ** 2 + 0.16 * q["bounce"] * (n == len(q["asks"]) - 1)
            dot = (col > land - 0.01) & (col < land + 0.13)
            rgb[near] += tone * (dot * (1 - gone) * 1.2 * level)[:, None]
    q["asks"] = [a for a in q["asks"] if a[0] < stay + 1.5]
