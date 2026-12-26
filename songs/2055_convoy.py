"""A sandstorm eats a convoy. Six white lamps drive round the floor in line while a brown-gold wall as tall
as the cube rolls in from one side, crawling with violet static. Lamps that drive into it gutter to amber;
at first they come out again, then one by one they don't, till only grit is left hissing past.
The drop lets the whole convoy through at once: amber trucks pour down every post and along the top beams,
nose to tail behind white headlights, then thin out till the storm has them. What's left is the eye: six lamps
standing in a ring and two torn walls spinning round above them. Each note of the lead flares the next lamp.
At the second drop the convoy drives the other way, up the posts, with a violet truck leading; then the storm
is a leaning funnel and the six have got up on top of it, driving round the rim.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Desert Storm", "artist": "Evan Pollack", "bpm": 128, "seconds": 286}
SWATCHES = {"lamp": "#fff4e0", "gold": "#ff9a1c", "brown": "#8a3a06", "static": "#8a24ff", "gutter": "#ff5a08"}
KNOBS = {"sand": Knob(1.0, 0.2, 1.4), "wind": Knob(1.0, 0.2, 2.5), "static": Knob(1.0, 0, 1.5)}
PADS = {"static": Pad("fire", "static"), "wall": Pad("hold", "gold")}
SIX = np.arange(6)


def streaks(rng, along, up):
    """Blown sand, 64 high and 512 long. It wraps, and every level from 0 to 1 is equally common."""
    noise = np.fft.rfft2(rng.standard_normal((64, 512)))
    fy, fx = np.fft.fftfreq(64)[:, None] * 64, np.fft.rfftfreq(512)[None] * 512
    tex = np.fft.irfft2(noise * np.exp(-np.square(fx / along) - np.square(fy / up)))
    return (np.argsort(np.argsort(tex.ravel())).reshape(tex.shape) / tex.size).astype(np.float32)


def lap(x, z):
    """How far round the square each light is: 0 to 4, one for each side."""
    side_x = np.abs(x) >= np.abs(z)
    return np.where(side_x, np.where(x > 0, 0.5 + z / 2, 2.5 - z / 2), np.where(z > 0, 1.5 - x / 2, 3.5 + x / 2)) % 4


def where_x(u):
    """The x of a place on the lap, -1 to 1."""
    u = u % 4
    return np.select([u < 1, u < 2, u < 3], [1.0, 3 - 2 * u, -1.0], 2 * u - 7)


def visit(f):
    """Which chorus of the song this is, if the deck knows: a jump into the last one still gets the last one's look."""
    song, count, was = f.track, 0, False
    if song and song.elapsed is not None:
        for part in song.phrases:
            if part.time > song.elapsed + 0.2:
                break
            count, was = count + (part.kind == "chorus" and not was), part.kind == "chorus"
    return count


def setup(cube):
    at = Place(cube)
    floor, rim = np.flatnonzero(at.y < -0.72), np.flatnonzero(at.y > 0.72)
    # the convoy's road: twice round the top beams, and down each post
    post = (np.abs(at.x) > 0.7) & (np.abs(at.z) > 0.7) & (at.y < 0.72)
    road = np.flatnonzero(post | (at.y > 0.72))
    way = np.where(post[road], (1 - at.up[road]) * 2, lap(at.x[road], at.z[road]))
    return {"road": (road, way.astype(np.float32), at.lane[road]), "hero": Hero("lead", 300, 950), "score": Score(), "at": at, "rng": cube.rng,
            "tex": streaks(cube.rng, 16, 12), "row": (at.up * 63).astype(int),
            "floor": (floor, lap(at.x[floor], at.z[floor])), "rim": (rim, lap(at.x[rim], at.z[rim])),
            "front": -1.25, "drive": 0.0, "blow": 0.0, "spin": 0.0, "life": np.ones(6), "taken": np.zeros(6, bool),
            "flare": np.zeros(6), "next": 0, "bolts": [], "push": 0.0, "began": 0, "lit": 0.0}


def grit(st, along, drift):
    """The sand's texture at every light, blowing along by drift turns."""
    return st["tex"][st["row"], ((along - drift) * 512).astype(int) % 512]


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    beats, ear, alive = f.dt / s.span, s.ear, min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(front=-1.25, life=np.ones(6), taken=np.zeros(6, bool), bolts=[], lit=0.0)
    eye = s.since < 34 or bool(s.drops and s.storm > 0.6)
    second = eye and (s.drops % 2 == 0 and s.drops > 0 or visit(f) >= 2)
    st["push"] = 1.0 if ear.beat and s.drive > 0.4 else st["push"] * np.exp(-beats / 0.35)
    st["flare"] *= np.exp(-beats / 0.45)
    if s.drop:
        st["flare"][:] = 1.0
    if h.note:
        st["next"] = (st["next"] + 1) % 6
        st["flare"][st["next"]] = 1.0
    st["blow"] += beats * k["wind"] * (0.035 + 0.05 * s.drive)
    st["drive"] = (st["drive"] + beats / 7) % 4

    # --- static: a few hard violet scraps of strip, inside the sand only
    st["bolts"] = [(r, a, age + beats) for r, a, age in st["bolts"] if age + beats < 0.7]
    if (ear.snap and len(st["bolts"]) < 10) or f.pad["static"].pressed:
        for _ in range(5):
            st["bolts"].append((int(st["rng"].integers(at.run.max() + 1)), st["rng"].random(), 0.0))

    if not eye:
        # --- the wall comes in, timed to arrive with the chorus if the deck knows when that is
        if st["began"] != s.drops:
            st["began"] = s.drops
            st.update(front=-1.25, life=np.ones(6), taken=np.zeros(6, bool))
        left = max(2.0, s.togo - 6) if s.togo < 90 else 170 * (1.35 - st["front"]) / 2.6 + 4
        st["front"] = min(1.35, st["front"] + beats * max(0.0, 1.35 - st["front"]) / left)
        far = (st["front"] + 1.25) / 2.6
        front = 1.3 if f.pad["wall"].active else st["front"] + 0.05 * st["push"]
        bulge = 0.16 * np.sin(at.y * 2.6 + st["blow"] * 9) + 0.08 * np.sin(at.y * 6 - st["blow"] * 14 + at.z * 3)
        deep = front + bulge - at.x        # how far inside the wall a light is
        in_wall = deep > 0
        tex = grit(st, (at.x + at.z * 0.6) * 0.16, st["blow"])
        thin = 0.5 + 0.24 * np.clip(deep, 0, 1.4)     # packed at the face, only grit further back
        sand = in_wall * (tex > thin)
        face = in_wall * (deep < 0.17)
        rgb += (sand * (0.35 + 0.5 * tex) * k["sand"] * alive)[:, None] * c["brown"]
        rgb += (np.maximum(face * (0.45 + 0.4 * st["push"]), sand * (tex > 0.9) * 0.5) * k["sand"] * alive)[:, None] * c["gold"]
        reach = in_wall

        # --- six lamps in line
        st["lit"] = max(st["lit"], min(6.0, 1 + s.opened / 6))
        u = st["drive"] - SIX * 0.36
        lost = where_x(u) < front - 0.1
        quota = int(np.clip(far * 7.5 - 1.2, 0, 6))
        # A lamp is only taken while it's in there, and never more of them than the storm has earned
        for i in np.flatnonzero(lost & ~st["taken"])[::-1]:
            if st["taken"].sum() < quota:
                st["taken"][i] = True
        goal = np.where(st["taken"], 0.0, np.where(lost, 0.3, 1.0)) * (SIX < st["lit"])
        st["life"] += (goal - st["life"]) * (1 - np.exp(-beats / np.where(goal < st["life"], 1.2, 0.4)))
        idx, where = st["floor"]
        ahead_way = 1
    else:
        # --- the convoy comes through first, then the walls are going round
        idx, where = st["rim"] if second else st["floor"]
        way = -1 if second else 1
        ahead_way = way
        st["spin"] = (st["spin"] + way * beats * k["wind"] / 8) % 1
        up = np.clip((s.since - 2) / 3, 0, 1) if s.since < 6 else 1.0
        if second:                          # a funnel, leaning, wide at the top
            lean = at.around - st["spin"] + 0.34 * at.up
            half = 0.05 + 0.17 * at.up
            clear = at.y < 0.70
        else:                               # two walls; every other scene they're torn into a spiral
            lean = at.around - st["spin"] + (0.22 * at.up if s.scene % 2 else 0.0)
            half = 0.115 + 0.02 * np.sin(at.y * 5 + st["blow"] * 20)
            clear = at.y > -0.70
        off = np.abs((lean * 2 + 0.5) % 1 - 0.5) / 2       # turns from the middle of the nearest wall
        body = (off < half * up) & clear
        tex = grit(st, at.around, st["blow"] * 1.6 * way)
        edge = body & (off > half * up - 0.022)
        sand = body & (tex > 0.36)
        rgb += (sand * (0.45 + 0.55 * tex) * k["sand"] * alive)[:, None] * c["brown"]
        rgb += (np.maximum(edge * (0.65 + 0.35 * st["push"]), sand * (tex > 0.72) * (0.5 + 0.5 * st["push"])) * k["sand"] * alive)[:, None] * c["gold"]
        reach = body
        u = SIX * 4 / 6 + 0.33 + (st["drive"] * (-1.5) if second else 0.0)
        st["life"][:] = 1.0

    for r, a, age in st["bolts"]:
        run = f.cube.runs[r]
        run = slice(run.start + int((run.stop - run.start) * a * 0.5), run.stop)
        rgb[run][reach[run]] = c["static"] * (k["static"] * alive * (1.0 if age < 0.25 else 0.55))
    if eye and s.since < 9:
        # --- trucks: a white nose and a long amber body, eight to the lap, fewer strips of them each beat
        road, along, lane = st["road"]
        place = along * 2 - (-1 if second else 1) * s.since * 1.5
        truck, part = np.floor(place).astype(int), place % 1
        if not second:
            part = 1 - part                 # measured back from the nose, whichever way it drives
        stay = lane < 1.05 - max(0.0, s.since - 1.5) / 6.5
        body, nose = (part < 0.72) & stay, (part < 0.13) & stay
        lead = (truck % 4 == 0) if second else np.zeros(len(road), bool)
        glow = alive * (1.0 if s.since < 2 else 0.85)
        rgb[road[body]] = c["gold"] * glow
        rgb[road[body & lead]] = c["static"] * glow
        rgb[road[nose]] = c["lamp"] * glow
    rgb *= s.light

    # --- the lamps, last. A flare is a bigger lamp and a longer beam in front of it
    ahead = ((where[:, None] - u[None, :]) * ahead_way + 2) % 4 - 2
    flare, life = st["flare"], st["life"]
    size = (0.075 if not eye else 0.10) + 0.05 * flare
    lamp = np.abs(ahead) < size
    beam = (ahead > 0) & (ahead < (0.16 if not eye else 0.12) + 0.22 * flare) & ~lamp
    if eye and not second:                  # standing still, the light spreads both ways
        beam = (np.abs(ahead) < 0.12 + 0.2 * flare) & ~lamp
    power = ((lamp * (0.72 + 0.28 * flare) + beam * (0.12 + 0.2 * flare)) * (life > 0.03) * np.minimum(1, 0.15 + life))
    best = power.argmax(axis=1)
    much = power[np.arange(len(idx)), best]
    warm = np.where(life > 0.6, 0, 1)[best][:, None]
    tint = c["lamp"] * (1 - warm) + c["gutter"] * warm
    on = much > 0
    rgb[idx[on]] = rgb[idx[on]] * 0.1 + (much[:, None] * tint)[on] * s.hero_light * alive
