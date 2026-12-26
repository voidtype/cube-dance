"""The Clifton bridge by night, slung corner to corner through the cube. Two stone towers stand on opposite posts,
a chain of milk-white bulbs sags between them, thin rods hang from it, and a dead-level deck crosses at the bottom.

In the intro the first tower stands alone and the chain is strung a bulb a beat to the other side, then the deck slides
out, and every drum is a heavy foot that lands on it one pace further over. In the breakdown only the bulbs sway above
the river. At the drop the deck breaks loose: it is a real sheet through the cube and it rocks about its long axis, one
side up, one side down, further with every growl of the bass, bulbs swinging over a tide of brown and teal. At the
second drop it goes right over like a propeller, wrung along its length, while the towers never move at all.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Bristol (Break Remix)", "artist": "Technimatic", "bpm": 174.0, "seconds": 292}
SWATCHES = {"stone": "#d9661c", "milk": "#fff0d2", "steel": "#00d8b4", "teal": "#006a78", "mud": "#6b2c08"}
BULBS = 14                                # on each half of the chain, tower to tower


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz.astype(np.float32).T
    u, w = (x - z) / 2.6, (x + z) / np.float32(np.sqrt(2))   # u: tower to tower, -1 to 1. w: across, metres
    upright = np.isin(g.edge, [0, 2, 4, 6])
    tower = (np.abs(u) > 0.70) & upright | (np.abs(u) > 0.84) & g.corner
    high = (y > 0.9) & ~tower                       # the top rails carry the chain
    low = (y < -0.9) & ~tower
    mid = (np.abs(u) < 0.27) & upright & ~high & ~low   # the two posts halfway over
    inrail = (np.abs(y) - 1.15) / 0.18 * np.sign(y)     # -1 to 1, bottom to top inside a rail
    T, H, L, M = (np.flatnonzero(q) for q in (tower, high, low, mid))
    course = (y[T] + 1.35) / 0.27                   # courses of stone, with a dark joint between them
    stone = (np.abs(u[T]) > 0.80) * (course % 1.0 > 0.30) * (0.6 + 0.4 * np.modf(np.floor(course) * 0.618)[0])
    portal = (np.abs(y[T] - 0.70) < 0.09) | (y[T] > 1.0)
    pace = (u[H] + 1) / 2 * BULBS
    D = np.concatenate((L, M, H))                   # everywhere the deck can reach
    return {"hero": Hero("bass", 50, 260), "score": Score(), "T": T, "H": H, "L": L, "M": M, "D": D,
            "u": u[D], "w": w[D], "y": y[D], "stone": stone.astype(np.float32), "portal": portal.astype(np.float32),
            "left": u[T] < 0, "bulb": np.clip(2.2 - 6.5 * np.abs(pace % 1.0 - 0.5), 0, 1), "which": np.floor(pace),
            "sag": -0.9 + 1.9 * u[H] ** 2, "hrail": inrail[H], "lrail": inrail[L],
            "strand": np.clip(2.2 - 6.5 * np.abs((y[M] * 4.2) % 1.0 - 0.5), 0, 1), "rod": np.abs(u[M]) < 0.03,
            "t": 0.0, "rock": 0.0, "amp": 0.0, "turn": 0.0, "steps": [], "foot": 0, "tide": 0.0, "acts": 0,
            "strung": 0.0, "deck": 0.0, "far": 0.0, "blow": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, b = s.ear, f.dt / s.span
    u, w, y, T, H, L, M, D = (st[q] for q in "u w y T H L M D".split())
    nl, nm = len(L), len(M)
    if f.discontinuity:
        st["steps"].clear()
        st["blow"] = 0.0
    st["t"] += b
    st["acts"] += s.drop
    t, alive = st["t"], min(1.0, 3 * f.energy)
    storm = s.storm if s.drops else 0.0
    wild = storm > 0.5
    scene = s.scene % 4
    over = st["acts"] >= 2                          # the later drops go right over

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-b / (up if to > st[name] else down or up)))

    # --- how much of the bridge has been built
    built = s.drops > 0 or s.opened > 96
    ease("strung", 1.0 if built else min(1.0, s.opened / 28), 1.0)
    ease("deck", 1.0 if built else np.clip((s.opened - 32) / 24, 0, 1), 1.0)
    ease("far", 1.0 if built or s.opened >= 28 else 0.0, 1.0)
    if s.drop:
        st["blow"], st["rock"], st["turn"] = 1.0, 0.0, 0.0
    st["blow"] *= np.exp(-b / 2.5)

    # --- the angle the deck has been thrown to
    ease("amp", storm * (0.42 + 0.30 * h.level) + 0.25 * st["blow"], 0.5, 1.5)
    slow = 2.0 if scene == 1 else 1.0
    st["rock"] += b * TAU / 4 / slow
    st["turn"] += b * TAU / 16 * (0.55 + 0.9 * h.level)
    roll = wild and over and scene % 2 == 0
    if roll:                                        # over it goes, wrung along its length
        angle, axle = st["turn"] + 0.55 * u * np.float32(np.sin(t * TAU / 32)), 0.0
    else:                                           # it rocks, and the wave runs along it
        angle = np.float32(st["amp"]) * np.sin(np.float32(st["rock"] % TAU) - (1.6 if scene in (1, 3) else 0.5) * u)
        axle = -0.955 + 0.90 * min(1.0, st["amp"] * 2.2)
    sheet = np.abs((y - axle) * np.cos(angle) - w * np.sin(angle))

    # --- feet: every drum is one heavy pace further over
    if (ear.kick or ear.snap) and s.drive > 0.3:
        st["foot"] += 1
        go = st["foot"] % 14
        st["steps"] = st["steps"][-3:] + [[0.0, -0.86 + 1.72 * (go + 0.5) / 14, 1.0 if ear.kick else 0.6]]
    foot = np.zeros(nl, np.float32)
    for one in st["steps"]:
        one[0] += b
        foot = np.maximum(foot, (np.abs(u[:nl] - one[1]) < 0.075) * one[2] * np.exp(-one[0] / 0.55))

    # --- the river, brown and teal, in the bottom of the bottom rails
    ease("tide", 0.14 + 0.55 * storm * (scene == 3) + 0.18 * (1 - s.drive), 4.0)
    ul, wl = u[:nl], w[:nl]
    top = -1.31 + st["tide"] * (1 + 0.55 * np.sin(5.2 * ul + 2.1 * wl - t * 0.6))
    silt = np.sin(7 * wl - 4 * ul + t * 0.45 + 2.0 * np.sin(3 * ul + t * 0.21))
    river = (y[:nl] < top) * ((0.30 + 0.25 * storm) * alive * s.light)
    out = np.zeros((len(D), 3), np.float32)
    out[:nl] = (river * (silt > 0.25))[:, None] * c["teal"] + (river * (silt < -0.25))[:, None] * c["mud"]

    # --- two towers that never move
    stands = np.where(st["left"], 1.0, st["far"]) * s.light
    tower = st["stone"] * (0.24 + 0.20 * s.drive) * (0.35 + 0.65 * alive) + st["portal"] * alive * (0.25 + 0.25 * storm)
    rgb[T] = (tower * stands)[:, None] * c["stone"]

    # --- the deck. Level, it's one hard line round the bottom. Loose, it's a sheet through the frame
    loose = min(1.0, 2.0 * st["amp"])
    thick = 0.04 + (0.17 if roll else 0.23) * loose
    deck = np.clip((thick - sheet) * 40, 0, 1) * (u < -1 + 2.1 * st["deck"])
    if wild and not roll:                           # in the rails it gallops from line to line
        ride = np.sin(np.float32(st["rock"] % TAU) - 5.0 * ul) * np.sign(wl)
        deck[:nl] = np.maximum(deck[:nl], 0.8 * (np.abs(st["lrail"] - ride) < 0.40))
    calm = 0.40 + 0.25 * s.drive
    deck *= (calm + (1.0 - calm) * storm * (0.70 + 0.30 * h.level)) * (0.3 + 0.7 * alive) * s.hero_light
    kerb = np.clip((0.05 - np.abs(sheet - thick)) * 40, 0, 1) * (0.7 * storm * s.light)     # pale on both faces
    on = deck > 0.05
    out[on] = deck[on, None] * c["steel"]

    # --- the chain: high at the towers, low in the middle, and it swings
    lo = st["strung"] * BULBS
    which = st["which"]
    swing = np.sin(t * TAU / 8 + 0.8 * which) * (0.25 + 0.75 * (1 - s.drive))
    swing += storm * 1.1 * np.sin(st["rock"] - 0.7 * which)
    chain = st["bulb"] * (np.abs(st["hrail"] - np.clip(st["sag"] + 0.55 * swing, -1, 1)) < 0.62) * np.clip(lo - which, 0, 1)
    chain *= 0.75 + 0.25 * np.sin(t * 0.8 + 2.4 * which)
    ym = y[nl:nl + nm]                              # the lowest bulbs hang down the middle posts
    hang = 0.62 - 0.16 * np.sin(t * TAU / 8) * (1 - s.drive) - 0.22 * storm * np.sin(st["rock"]) * np.sign(w[nl:nl + nm])
    drip = (ym > hang) * st["strand"] * (lo > BULBS / 2) * (1 - 0.75 * on[nl:nl + nm])
    rods = (ym < hang) * (ym > axle) * st["rod"] * (st["deck"] * 0.10 * (1 - storm))
    milk = kerb
    glow = (0.80 + 0.20 * storm) * (0.3 + 0.7 * alive) * s.hero_light
    milk[nl + nm:] = np.maximum(milk[nl + nm:], chain * glow)
    milk[nl:nl + nm] = np.maximum(milk[nl:nl + nm], (drip + rods) * glow)
    milk[:nl] = np.maximum(milk[:nl], foot * ((on[:nl] if wild else st["deck"] > 0.3) * 0.8 * alive * s.light))
    rgb[D] = np.maximum(out, milk[:, None] * c["milk"])
