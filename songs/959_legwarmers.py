"""An aerobics class in legwarmers. Striped cuffs in peach, mint and lemon slide up and down all four
posts in strict unison, and a white headband hops along the top front edge with every word of the hook.
While the filter is shut the stripes are thin outlines; as it opens they fill in. The drop pulls every
cuff to full height and kicks striped legs out along the floor, left, right, with a hot pink shoe on the
end; every eight bars the routine changes: kicks, star jumps, grapevine, sprint. The breakdown is the
stretch: cuffs slumped round the ankles, one long leg sliding slowly across the front."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "7273370_Call_On_Me__Eric_Prydz_Vs_Retarded_Funk_Mix__Eric_Prydz_Vs_Retarded_Funk_Mix",
        "artist": "", "bpm": 126.31, "seconds": 454}
SWATCHES = {"peach": "#ff6a3a", "mint": "#25f59a", "lemon": "#ffe02e", "shoe": "#ff2a8c", "towel": "#fff6ee"}
HOPS = (-0.48, 0.0, 0.48, 0.0)


def setup(cube):
    at = Place(cube)
    axis = np.abs(np.stack((at.x, at.y, at.z), 1)).argmin(axis=1)
    post, wide, deep = axis == 1, axis == 0, axis == 2
    low, front = at.y < 0, at.z > 0
    # A leg grows from the foot of a front post: across the front, and back along its own side.
    # The row behind does the same moves in a mirror.
    from_left = np.where(wide, (at.x + 1) / 2, np.where(at.x < 0, (1 - at.z) / 2, 9.0))
    from_right = np.where(wide, (1 - at.x) / 2, np.where(at.x > 0, (1 - at.z) / 2, 9.0))
    behind = wide & ~front
    from_left, from_right = np.where(behind, from_right, from_left), np.where(behind, from_left, from_right)
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "post": post,
            "floor": np.flatnonzero(low & ~post), "roof": np.flatnonzero(~low & ~post),
            "posts": np.flatnonzero(post), "band": np.flatnonzero(~low & wide),
            "left": from_left.astype(np.float32), "right": from_right.astype(np.float32),
            "pair": (at.x > 0) ^ (at.z > 0),
            "ph": 1.0, "n": 0, "centre": -0.5, "half": 0.2, "open": 0.2, "legs": np.zeros(2), "arms": 0.0,
            "hop": 0, "hx": 0.0, "pop": 0.0, "stretch": 0.0, "scroll": 0.0, "tall": np.ones(2)}


def stripes(pal, v, fill, shift=0.0):
    """Knitted bands: hard-edged colour, then a dark gap that closes as the filter opens."""
    k = v * 3.6 + shift
    whole = np.floor(k)
    return pal[whole.astype(int) % 3] * ((k - whole) < fill)[:, None]


def render(f, rgb):
    m, h, g, c, dt = f.state, f.state["hero"], f.state["at"], f.colour, f.dt
    s = m["score"].follow(f, h)
    ear, step = s.ear, dt / s.span
    pal = np.stack((c["peach"], c["mint"], c["lemon"]))
    alive = min(1.0, 3 * f.energy)

    def ease(name, to, beats):
        m[name] = m[name] + (to - m[name]) * (1 - np.exp(-step / beats))

    m["ph"] += step
    if ear.beat:
        m["n"] += 1
        m["ph"] = 0.0
    n, up = m["n"], m["n"] % 2 == 0
    storm = s.storm > 0.6
    busy = s.drive > 0.45
    scene = (s.scene + 2 * max(0, s.drops - 1)) % 4 if storm else -1
    ease("open", np.clip(0.15 + 0.35 * s.drive + 0.7 * ear.air + 0.5 * storm, 0.15, 1.0), 1.0)
    fill = 0.20 + 0.50 * m["open"]

    # --- the routine: where the cuffs are, how far each leg and the arms reach ---
    legs, arms, tall = np.zeros(2), 0.0, np.ones(2)
    if storm:
        half, centre = 1.1, 0.0
        if scene == 0:  # kick left, kick right
            legs[n % 2], arms = 0.86, 0.0
        elif scene == 1:  # star jumps
            legs[:], arms = (0.47 if up else 0.0), (0.42 if up else 0.0)
            half = 1.1 if up else 0.55
        elif scene == 2:  # grapevine: one diagonal pair tall, the other squatting
            tall[:] = (1.0, 0.36) if up else (0.36, 1.0)
            legs[n // 2 % 2] = 0.86 if up else 0.45
        else:  # sprint
            legs[n % 2], legs[1 - n % 2], arms = 0.70, 0.28, 0.30
    elif busy:  # the warm-up: slide up, slide down
        half, centre = 0.36 + 0.10 * (s.opened > 64), (0.42 if up else -0.42)
        legs[n // 2 % 2] = (0.62 if up else 0.12) if s.opened > 16 else 0.0
    else:  # the stretch
        half, centre = 0.30 + 0.08 * h.level, -0.62
    m["stretch"] += step
    if not busy and not storm:
        slow = 0.5 - 0.5 * np.cos(np.pi * m["stretch"] / 8)
        legs[int(m["stretch"] // 16) % 2] = 0.12 + 0.8 * slow
    if s.since < 2:  # it lands with both legs out
        legs[:] = 0.47
    pace = 0.13 if busy or storm else 1.2
    ease("half", half, pace), ease("centre", centre, pace), ease("arms", arms, 0.11)
    m["legs"] += (legs - m["legs"]) * (1 - np.exp(-step / (0.12 if busy or storm else 0.6)))
    m["tall"] += (tall - m["tall"]) * (1 - np.exp(-step / 0.13))
    # The stripes themselves climb: a notch on every beat, twice as fast in the sprint
    m["scroll"] -= step * np.exp(-m["ph"] / 0.18) * (storm * (6.0 if scene == 3 else 3.6))

    # --- cuffs ---
    i, y = m["posts"], g.y[m["posts"]]
    high = np.where(m["pair"][i], m["tall"][0], m["tall"][1])
    top, foot = m["centre"] + m["half"], m["centre"] - m["half"]
    top = -1.05 + (top + 1.05) * high
    if s.since < 1:  # the drop: yanked up from the ankles in half a beat
        top = np.minimum(top, -1.05 + 7.0 * s.since)
    on = (y < top) & (y > foot)
    hem = on & ((top - y < 0.07) | (y - foot < 0.05))  # the ribbed ends
    kick = 0.68 + 0.42 * np.exp(-m["ph"] / 0.3)
    rgb[i] += stripes(pal, y, fill, m["scroll"]) * (on * kick * alive)[:, None]
    rgb[i[hem]] = c["towel"] * (0.75 * kick * alive)

    # --- legs along the floor, a shoe on each ---
    i = m["floor"]
    for side, name in enumerate(("left", "right")):
        reach = m["legs"][side]
        if reach < 0.04:
            continue
        u = m[name][i]
        rgb[i] = np.where((u < reach)[:, None], stripes(pal, u * 2, fill, side) * (0.9 * alive), rgb[i])
        shoe = i[(u < reach) & (u > reach - 0.13)]
        rgb[shoe] = c["shoe"] * alive

    # --- arms along the roof: the clap swings them in ---
    i = m["roof"]
    reach = max(m["arms"], 0.30 * ear.crack * busy)
    if reach > 0.03:
        u = np.minimum(m["left"][i], m["right"][i])
        rgb[i] += stripes(pal, u * 2, fill, 1) * ((u < reach) * 0.9 * alive)[:, None]
    rgb *= s.light * (1 - 0.18 * h.shine)

    # --- the headband, one hop per word ---
    if h.note:
        m["hop"] += 1
        m["pop"] = 1.0
    m["pop"] *= np.exp(-step / 0.5)
    ease("hx", HOPS[m["hop"] % 4], 0.10)
    i = m["band"]
    off = np.abs(g.x[i] * np.where(g.z[i] > 0, 1, -1) - m["hx"])
    size = 0.20 + 0.20 * h.level + 0.08 * m["pop"]
    glow = alive * s.hero_light * (0.45 + 0.55 * max(h.level, m["pop"]))
    rgb[i[off < size + 0.12]] = 0.0  # a dark rim, so it always stands clear
    rgb[i[off < size]] = c["towel"] * glow
    rgb[i[off < size * 0.28]] = c["shoe"] * glow
