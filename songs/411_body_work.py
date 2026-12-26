"""A skipping rope, caught by a strobe camera. One coral rope whips over the top, down the front
and under the floor, leaving hard-edged ghosts of itself, and cracks white where it hits the ground on
the snare. Somebody blue is jumping on the two front posts, and every jump chalks one more mark along
the top of the front. In a breakdown the rope only sways, slack, along the floor. The drop is double dutch: a mint
rope turns against the coral one and one of them hits the ground on every beat, with double-unders to end
each phrase, then both turn round to spin flat across the front.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "05. Circadian - Body Work", "artist": "", "bpm": 174.01, "seconds": 242}
SWATCHES = {"coral": "#ff3b2e", "hot": "#ffb09a", "mint": "#1fffa0", "chalk": "#f4fff8", "kit": "#1c2cff"}
MARKS = 16


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    front = z > 0.75
    bow = 1 - np.minimum(1, x * x)
    st = {
        "hero": Hero("bass"), "score": Score(), "at": g, "clock": 0.0,
        # angle from the top, growing down the front (skipping) or down the right (turned to face the crowd)
        "over": np.arctan2(z, y) + 0.45 * bow, "face": np.arctan2(x, y) - 0.25 * (1 - z) / 2,
        "legs": front & (np.abs(x) > 0.75), "chalkline": front & (y > 0.88),
        "mark": np.clip(((x + 1) / 2 * MARKS), 0, MARKS - 0.01),
        "floor": y < -0.86, "near": np.where(front, 1.0, 0.6),
        "jumps": 0, "turn": 0, "click": 0.0, "slack": 0.0, "land": 0.0, "count": 0.0,
    }
    for name, v in st.items():
        if isinstance(v, np.ndarray) and v.dtype == np.float64:
            st[name] = v.astype(np.float32)
    return st


def rope(angle, phi, way, width, ghosts, spacing=0.27):
    """The rope itself, and the ghosts it left behind, all with hard sides."""
    ago = float(way * phi + width) - way * angle
    ago -= TAU * np.floor(ago / TAU)
    core = np.clip((2 * width - ago) / 0.03, 0, 1)
    step = ago / spacing
    k = np.floor(step)
    fade = 0.74 ** np.arange(26) * np.clip(ghosts - np.arange(26), 0, 1)
    ghost = np.clip((0.62 - step + k) / 0.06, 0, 1) * fade.astype(np.float32)[k.astype(int)] * (1 - core)
    return core, ghost


def render(f, rgb):
    st, g, c, a, dt = f.state, f.state["at"], f.colour, f.audio, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    alive = min(1.0, 4 * f.energy)
    # A clock in beats that sits on the bar when the deck knows it
    if f.discontinuity:
        st["jumps"], st["click"], st["count"] = 0, 0.0, 0.0
    st["clock"] += dt / s.span
    there, size = (f.track.beat - 1 + a.beat, 4) if f.track and f.track.beat else (a.beat, 1)
    off = (there - st["clock"] + size / 2) % size - size / 2
    st["clock"] += off * (1 - np.exp(-dt / 0.12))
    t = st["clock"]

    storm = s.storm > 0.6
    st["slack"] += ((s.drive < 0.35) - st["slack"]) * (1 - np.exp(-dt / (0.8 if s.drive < 0.35 else 0.15)))
    slack = st["slack"]
    hold = np.clip(s.togo / 6, 0.0, 1.0)  # the build: the ghosts vanish, then only the rope
    scene = s.scene % 4 if storm else 0
    burst = storm and s.since % 16 >= 12  # double-unders for the last bar of four
    rate = 1.0 if burst else 0.5 if storm or s.drive > 0.5 or s.opened > 32 else 0.25
    phi = TAU * rate * t
    sway = np.pi + 0.85 * np.sin(TAU * t / 8)
    way = 1
    if slack > 0.5:  # hanging low, swinging to the crowd and back
        phi, way = sway, 1 if np.cos(TAU * t / 8) > 0 else -1

    # Every time it passes under the feet
    turn = int(np.floor((phi - np.pi) / (np.pi if storm and not burst else TAU))) if slack <= 0.5 else int(np.floor(t / 4))
    if turn != st["turn"]:
        st["turn"] = turn
        if alive > 0.3:
            st["click"] = 1.0 if slack <= 0.5 else 0.25
            st["jumps"] = st["jumps"] % MARKS + 1
            st["count"] = 1.0
    st["click"] *= np.exp(-dt / (0.28 * s.span))
    st["count"] *= np.exp(-dt / s.span)
    st["land"] = 1.0 if ear.kick else st["land"] * np.exp(-dt / (0.4 * s.span))

    width = 0.10 + 0.07 * h.level * (1 - slack) + (0.05 if storm else 0)
    ghosts = (6.0 if storm else 4.5) * (0.4 + 0.6 * s.drive) * (0.15 + 0.85 * hold)
    if slack > 0.5:  # it leaves nothing behind at each end of the swing
        width, ghosts = 0.17, 5.0 * abs(np.cos(TAU * t / 8))
    if storm and scene == 1:
        first, second = "face", "face"
    elif storm and scene == 2:
        first, second = "over", "face"
    elif storm and scene == 3:
        first, second = "face", "over"
    else:
        first, second = "over", "over"
    if storm and s.drops % 2 == 0:  # the next drop starts turned to the crowd
        first, second = ("over", "face")[first == "over"], ("over", "face")[second == "over"]

    core, ghost = rope(st[first], phi, way, width, ghosts)
    dim = alive * (0.55 + 0.45 * min(1, s.drive + s.storm))
    rgb += (ghost * 0.85 * dim)[:, None] * c["coral"]
    if storm:
        core2, ghost2 = rope(st[second], -phi + np.pi, -1, width, ghosts)
        rgb += (ghost2 * 0.8 * dim * s.storm)[:, None] * c["mint"]
        rgb += (core2 * s.storm * dim)[:, None] * (0.6 * c["mint"] + 0.4 * c["chalk"])

    # The jumper: up as the rope comes under, squashed by the kick
    under = abs(np.cos(phi)) if storm and not burst else -np.cos(phi)
    hop = (0.62 if storm else 0.45) * max(0.0, under) ** 1.5 * (1 - slack)
    tall = 1.05 - 0.35 * st["land"] * (1 - slack) - 0.35 * (1 - hold)
    low = -1.02 + hop
    y = g.y
    body = st["legs"] * np.clip((y - low) / 0.04, 0, 1) * np.clip((low + tall - y) / 0.04, 0, 1)
    rgb += (body * alive * (0.55 + 0.35 * st["land"] * min(1, s.drive + 0.2)))[:, None] * c["kit"]

    # Chalk marks along the top of the front, one for each jump
    m = st["mark"]
    box = st["chalkline"] * (np.abs(m % 1 - 0.5) < 0.30)
    done = m < st["jumps"]
    newest = done & (m >= st["jumps"] - 1)
    rgb += (box * (0.30 * done + 0.7 * st["count"] * newest) * alive * hold)[:, None] * c["chalk"]

    # Crack: the ground goes white from the middle of each side outward
    reach = 0.25 + 1.0 * (1 - st["click"]) ** 0.6
    edge = np.maximum(np.minimum(np.abs(g.x), np.abs(g.z)), 0)
    crack = st["floor"] * (edge < reach) * st["near"] * st["click"]
    rgb += (crack * alive * (0.35 + 0.3 * s.drive))[:, None] * c["chalk"]
    rgb *= s.light

    rgb *= (1 - 0.75 * core * alive * s.hero_light)[:, None]
    rgb += (core * alive * s.hero_light * (0.75 + 0.25 * h.level))[:, None] * (0.55 * c["coral"] + 0.45 * c["hot"])
