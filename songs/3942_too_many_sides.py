"""Something with too many sides visits people who live in a flat world. It is a real four-dimensional solid,
turning in four dimensions, and the cube shows the slice of it that is here now.
In the intro only the floor can see it: a violet slice slides along the bottom of the front, swells, shrinks and
climbs the feet of the two front posts, over a deep blue ghost of the floor. At the drop the floor tilts up and the whole thing stands in the
frame at once: copper and violet facets with hard white creases, sliding through each other. Each bass growl
pushes it through the fourth direction so it turns inside out, each snare flicks it to a new angle, and every
few bars it is a different solid. In the breakdown it sinks back through the floor. Two beats before the second
drop it falls flat, then stands up again as another solid, bigger, with its colours swapped.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "7th Dimension", "artist": "KOAN Sound", "bpm": 98.97, "seconds": 218}
SWATCHES = {"violet": "#7a1cff", "copper": "#ff6a1c", "crease": "#fff0dc", "deep": "#2a08a0", "rust": "#a02808"}


def spin(a, b, angle):
    m = np.eye(4, dtype=np.float32)
    c, s = np.cos(angle), np.sin(angle)
    m[a, a], m[a, b], m[b, a], m[b, b] = c, -s, s, c
    return m


def fresh(st):
    st.update(turn=np.array([0.3, 0.5, 0.2]), flick=np.zeros(3), step=0, growl=0.0, rise=0.0, drift=0.0,
              flip=0.0, side=0.0, loud=0.0)


def setup(cube):
    st = {"hero": Hero("bass", 45, 260), "score": Score(fade=False), "p": np.array(cube.xyz, np.float32),
          "floor": np.flatnonzero(cube.xyz[:, 1] < -1.08), "foot": (cube.xyz[:, 1] < -1.08) | (cube.xyz[:, 2] > 0.95) & (np.abs(cube.xyz[:, 0]) > 0.95),
          "front": (0.6 + 0.4 * np.clip(cube.xyz[:, 2] / 1.0, -0.6, 1)).astype(np.float32)}
    fresh(st)
    return st


def solid(kind, q):
    """Three regular solids with 8, 24 and 16 cells. How far out each light is, how near a crease, and which facet."""
    a = np.abs(q)
    if kind == 2:                                   # every sign counts: a facet for each way through
        far = 0.62 * a.sum(axis=1)
        crease = a.min(axis=1)
        odd = (q > 0).sum(axis=1) % 2
        return far, crease, odd
    order = np.sort(a, axis=1)
    first = a.argmax(axis=1)
    if kind == 0:                                   # the largest of four
        return 1.0 * order[:, 3], order[:, 3] - order[:, 2], (first + (q[np.arange(len(q)), first] > 0)) % 2
    return 0.74 * (order[:, 3] + order[:, 2]), order[:, 2] - order[:, 1], (first + (q[:, 0] > 0)) % 2


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        fresh(st)
    db = min(f.dt / s.span, 0.2)
    ease = lambda b: 1 - np.exp(-db / b)

    # Flat world or not: it stands up while the beat is on
    wave = f.audio.wave
    loud = 0.3 if wave is None else float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
    st["loud"] += (loud - st["loud"]) * ease(0.35)
    up = s.drop or s.ear.drive > 0.45 and st["loud"] > 0.18
    sink = s.togo < 2 and not s.drop  # it falls flat just before it comes back
    up = up and not sink
    st["rise"] += (up - st["rise"]) * ease(0.12 if up else 0.2 if sink else 1.5)
    rise = st["rise"]

    # The bass pushes it through the fourth direction, the snare flicks it round
    st["growl"] += (h.level * (0.35 + 0.65 * h.pitch) - st["growl"]) * ease(0.1 if h.level > st["growl"] else 0.3)
    growl = st["growl"]
    if h.note:
        st["flip"] = 1.0 - round(st["flip"])
    st["side"] += (st["flip"] - st["side"]) * ease(0.12)
    if s.ear.snap and s.drive > 0.3:
        st["step"] += 1
        st["flick"][st["step"] % 3] += 0.6 if st["step"] % 2 else -0.6
    if s.drop:
        st["flick"][:] += (1.2, -0.9, 0.7)
    move = st["flick"] * ease(0.16)
    st["flick"] -= move
    st["turn"] += move + np.array([0.10, 0.075, 0.055]) * db * (0.8 + 1.4 * growl)
    st["drift"] += db * (0.16 + 0.1 * rise)
    a, b, d = st["turn"]
    m = spin(0, 3, a) @ spin(1, 2, b) @ spin(0, 1, 0.7 * d + 0.4) @ spin(2, 3, d) @ spin(1, 3, 0.6 * a)
    act = (s.scene if s.drops else s.opened // 32) + s.drops
    kind = (0, 1, 2)[int(act) % 3]
    way = 0.55 * np.sin(st["drift"]) + (0.75 * growl) * (2 * st["side"] - 1)
    if rise < 0.5:
        way = 0.95 * np.sin(1.4 * st["drift"]) + 0.35 * growl
        kind = 0 if s.drops == 0 else 2
    p = st["p"]
    if rise < 0.5:                                  # the slice runs on from the floor up the front posts
        p = p.copy()
        p[:, 1] = -1.3 + 0.35 * (p[:, 1] + 1.3)
    q = p @ (m[:, :3].T / 1.3) + m[:, 3] * np.float32(way)

    far, crease, odd = solid(kind, q)
    # It is always as big as it takes to cross this much of the frame, whichever way it lies
    if rise < 0.5:
        share, seen = 0.52 + 0.22 * np.sin(1.4 * st["drift"]) + 0.2 * growl, far[st["floor"]]
    else:
        share, seen = 0.52 + 0.14 * s.ear.thump + 0.22 * growl, far
        if s.drops > 1:                             # the second time it lands bigger
            share += 0.16 * np.exp(-s.since / 10)
    k = int(np.clip(share, 0.04, 0.88) * (len(seen) - 1))
    size = float(np.partition(seen, k)[k])
    gap = far - size
    within = gap < 0
    # Shells inside the solid, so it is hollow and its walls slide through each other
    shell = np.abs((gap * 2.6 + 0.35 * st["drift"]) % 1.0 - 0.5) > 0.26
    sharp = np.clip(1.5 - crease / 0.026, 0, 1) * (far < size + 0.12)
    wall = np.clip(1.5 - np.abs(gap) / 0.032, 0, 1)
    beat = 0.45 + 0.55 * s.ear.thump
    swap = st["side"] > 0.5                         # inside out: the two colours change places
    odd = odd.astype(bool) ^ swap ^ (s.drops > 1 and rise >= 0.5)
    main = np.where(odd[:, None], c["copper"], c["violet"])
    dim = np.where(odd[:, None], c["rust"], c["deep"])
    lit = within & shell
    stand = main * (lit * (0.42 + 0.5 * beat * (0.6 + 0.4 * growl)))[:, None] + dim * ((within & ~shell) * 0.22)[:, None]
    stand += c["crease"] * np.maximum(0.75 * sharp * within * (0.5 + 0.5 * s.ear.crack), 0.95 * wall)[:, None]

    if rise > 0.02:
        # A level that flies up from the floor uncovers it, and sinks again
        shown = st["p"][:, 1] < -1.45 + 3.0 * rise
        rgb += stand * (shown * st["front"] * (0.3 + 0.7 * rise))[:, None]
    if rise < 0.98:
        # What the flat people see: the slice through their floor, thick and bright on the front
        climb = -0.82 + 0.16 * np.sin(2.3 * st["drift"]) + 0.24 * h.level
        floor = st["foot"] & (st["p"][:, 1] < climb)
        mark = floor * np.maximum(within * 0.55, wall)
        ghost = floor * 0.35
        flat = c["violet"] * mark[:, None] + c["crease"] * (floor * sharp * within * 0.8)[:, None] + c["deep"] * ghost[:, None]
        rgb += flat * ((1 - rise) * (0.8 + 0.3 * h.level) * st["front"])[:, None]
    np.clip(rgb, 0, 1, out=rgb)
