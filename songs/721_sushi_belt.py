"""A sushi belt after dark. Lacquered plates glide round the floor rails at walking pace, each with its own
topping, and a clear dome lifts up the front post off every plate that passes; round the back it comes down again.
Each note of the loop picks the next plate and makes it glow. The drop sends the belt up a level: two belts climb the
frame in opposite directions and pass each other on the two side posts, under four paper lamps, and the domes
travel up from one belt to the other. Chopsticks reach down on the snares. After the second drop the lamps turn jade
and plum and the belts run fuller. In the breakdown the kitchen closes: one swinging lamp, plates creeping, covered."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "The Evening Loop (Was A Be Remix)", "artist": "Technimatic", "bpm": 175.0, "seconds": 296}
SWATCHES = {"salmon": "#ff5a2a", "jade": "#00c774", "plum": "#b01cd0", "egg": "#ffc21a", "tuna": "#ff1238",
            "wasabi": "#9be62a", "rice": "#fff0dc", "gold": "#ff9a1e", "dome": "#bfe6ff", "lamp": "#ff8a2c"}
KNOBS = {"lamps": Knob(1.0, 0, 1.5)}
PADS = {"serve": Pad("fire", "salmon")}
MENU = ("salmon", "jade", "plum", "egg", "tuna", "wasabi")
FLOOR, ROOF = (5, 4, 0, 1), (7, 3, 2, 6)                      # level belts, in opposite directions
CLIMB, DIVE = (5, 4, 6, 2, 3, 1), (7, 6, 4, 0, 1, 3)          # sloping belts that meet on the side posts


def setup(cube):
    g = Place(cube)
    belts = {}
    for name, stops in (("floor", FLOOR), ("roof", ROOF), ("climb", CLIMB), ("dive", DIVE)):
        legs = [cube.route(a, b) for a, b in zip(stops, stops[1:] + stops[:1])]
        parts = []
        for odd in (0, 1):  # every other rail, so that no corner is in a part twice
            parts.append((np.concatenate([at for at, _ in legs[odd::2]]),
                          np.concatenate([2 * k + odd + way for k, (_, way) in enumerate(legs[odd::2])]).astype(np.float32)))
        belts[name] = (len(stops), parts)
    front, back = (np.flatnonzero(g.post & (g.quarter == q)) for q in (0, 2))
    sides = [np.flatnonzero(g.post & (g.quarter == q)) for q in (1, 3)]
    up = g.up.astype(np.float32)
    lamps = []
    for i in (7, 6, 2, 3):
        d = np.linalg.norm(cube.xyz - cube.corner_xyz[i], axis=1).astype(np.float32)
        lamps.append((np.flatnonzero(d < 1.2), d[d < 1.2]))
    behind = np.flatnonzero(cube.xyz[:, 2] < -1.0)
    return {"hero": Hero("lead", 300, 900), "score": Score(), "up": up, "belts": belts, "front": front, "back": back,
            "sides": sides, "lamps": lamps, "behind": (behind, cube.xyz[behind].astype(np.float32)), "layer": np.zeros((cube.n, 3), np.float32),
            "go": 0.0, "pick": 0, "glow": np.zeros(36, np.float32), "clock": 0.0, "stick": 9.0, "hand": 0, "pace": 1.0,
            "lit": 0.0}


def belt(st, menu, c, name, plates, shown, power, reach, tick):
    """Plates evenly spaced on a loop of rails. Light goes to the brighter of what's there, so corners don't add up."""
    length, parts = st["belts"][name]
    layer, pitch = st["layer"], length / plates
    go = st["go"] * pitch  # one plate passes the front post in one unit of go
    for at, s in parts:
        place = (s - go) / pitch
        k = np.rint(place)
        d = np.abs(place - k) * pitch
        round_ = np.minimum(s, length - s)
        laid = round_ < reach
        # The belt: small dim slats that move with the plates
        slats = np.flatnonzero(laid & (d > 0.17) & (((s - go) * 9) % 1.0 < 0.28))
        layer[at[slats]] = np.maximum(layer[at[slats]], c["gold"] * (tick * power))
        if reach < length / 2:                              # the end that is being laid
            tip = np.flatnonzero(np.abs(round_ - reach) < 0.11)
            layer[at[tip]] = np.maximum(layer[at[tip]], c["rice"] * power)
        # The plates: only the lights under one
        k = k.astype(int) % plates
        on = np.flatnonzero(laid & (k < shown) & (d < 0.23))
        d, k = d[on], k[on]
        covered = ((k * pitch + go) % length > length / 2)[:, None]
        glow = st["glow"][k]
        size = 0.115 + 0.05 * glow
        food = np.clip((size - d) * 60, 0, 1) * (1 - 0.75 * ((d > 0.035) & (d < 0.055)))  # a dark cut across it
        rim = np.clip(1 - np.abs(d - size - 0.035) * 60, 0, 1)
        light = menu[k % len(menu)] * (food * (0.42 + 0.95 * glow))[:, None] * np.where(covered, 0.45, 1.0)
        light += np.where(covered, c["dome"] * 0.55, c["gold"] * 0.6) * (rim * (1 + glow))[:, None]
        light += c["rice"] * (np.clip((0.022 - d) * 90, 0, 1) * glow)[:, None]
        layer[at[on]] = np.maximum(layer[at[on]], light * power)

def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h, up = st["hero"], st["up"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st["glow"][:] = 0
        st.update(stick=9.0, lit=0.0)
    alive = min(1.0, 3 * f.energy)
    raging, calm = s.storm > 0.5, s.calm > 6
    late = s.drops > 1
    st["clock"] += beats
    st["pace"] += ((0.3 if calm else 1.0) - st["pace"]) * (1 - np.exp(-beats / 3))
    st["go"] = (st["go"] + (-1 if f.reverse else 1) * beats / 4 * st["pace"]) % 72  # a plate every bar

    st["glow"] *= np.exp(-beats / 1.1)
    level = s.scene % 2 == 1
    plates = ((6 if not late else 8) if level else (9 if not late else 12)) if raging else 6
    shown = plates if raging or s.drops else int(min(6, 2 + s.opened // 32))
    if h.note or f.pad["serve"].pressed:
        st["pick"] = (st["pick"] + 1) % max(shown, 1)
        st["glow"][st["pick"]] = 1.0
        if raging:
            st["glow"][(st["pick"] + plates // 2) % plates] = 1.0
    if s.drop:
        st["glow"][:] = 1.0

    # --- paper lamps, soft round pools hanging in the top corners ------------------------------
    st["lit"] += ((1.0 if raging else 0.0) - st["lit"]) * (1 - np.exp(-beats / (0.1 if raging else 3)))
    fresh = np.exp(-s.since / 2.5)
    k = f.knob["lamps"] * alive
    if st["lit"] > 0.02:
        for i, (at, d) in enumerate(st["lamps"]):
            tone = c[("jade", "plum")[i % 2]] if late else c["lamp"]
            r = 0.42 + 0.10 * ear.thump + 0.50 * fresh
            pool = np.clip((r - d) * 9, 0, 1) * (0.35 + 0.65 * np.clip(1 - d / r, 0, 1))
            paper = 1 - 0.6 * ((d * 9) % 1.0 > 0.7)         # the ribs of the lamp
            rgb[at] += tone * (pool * paper * st["lit"] * k * (0.42 + 0.25 * ear.thump + 0.6 * fresh))[:, None]
    if not raging:                                         # one lamp swings over the counter at the back
        swing = 0.75 * np.sin(st["clock"] * TAU / 16)
        at, p = st["behind"]
        wide = 0.10 + 0.30 * (1.3 - p[:, 1]) / 2.6
        beam = np.abs(p[:, 0] - swing * (1.3 - p[:, 1]) / 2.6 * 1.5) < wide * (1.7 if calm else 1.0)
        rgb[at] += c["lamp"] * (beam * (0.42 if calm else 0.22) * k * (1 - st["lit"]))[:, None]

    # --- chopsticks: two ivory lines reach down a side post on the snare and pinch -------------------
    st["stick"] += beats
    if ear.snap and s.drive > 0.5 and st["stick"] > 0.9:
        st["stick"], st["hand"] = 0.0, st["hand"] ^ 1
    if st["stick"] < 1.6 and (raging or s.opened > 32):
        at = st["sides"][st["hand"]]
        tip = 1 - 0.62 * np.sin(np.clip(st["stick"] / 1.6, 0, 1) * np.pi) ** 0.6
        stick = np.clip((up[at] - tip) * 40, 0, 1)
        end = np.clip(1 - np.abs(up[at] - tip - 0.04) * 22, 0, 1)
        rgb[at] += c["rice"] * (0.13 * stick + 0.75 * end)[:, None]
    rgb *= s.light

    # --- the belts, last ----------------------------------------------------------------------
    st["layer"][:] = 0
    menu = np.array([c[n] for n in MENU], np.float32)
    power = max(alive, 0.25) * s.hero_light * (0.75 if calm else 1.0)
    tick = 0.10 + 0.16 * ear.thump * s.drive
    reach = 9.0 if s.since > 3 else 0.35 + s.since * 1.3     # after a drop the belts are laid from the front post
    if raging:
        pair = ("floor", "roof") if level else ("climb", "dive")
        for name in pair:
            belt(st, menu, c, name, plates, shown, power, reach, tick)
    else:
        belt(st, menu, c, "floor", plates, shown, power, 9.0, tick)
    rgb += st["layer"]

    # The domes: up the front post as a plate goes by, down the back post onto one that needs covering
    u = st["go"] % 1.0
    top = 1.0 if raging else 0.62
    rise = min(1.0, u / 0.6)
    rise = rise * rise * (3 - 2 * rise)
    fade = np.clip((0.85 - u) / 0.25, 0, 1) if not raging else np.clip((0.75 - u) / 0.1, 0, 1)
    # Before the belt has filled, only plates that exist have a dome
    front_plate = int(-np.floor(st["go"])) % plates
    if (front_plate < shown) and not calm:
        for at, y in ((st["front"], rise * top), (st["back"], (1 - rise) * top)):
            gap = up[at] - y
            shell = np.clip(1 - np.abs(np.abs(gap) - 0.075) * 45, 0, 1)  # its two sides
            knob = np.clip(1 - np.abs(gap) * 50, 0, 1)
            rgb[at] += c["dome"] * ((shell + 0.5 * knob) * 0.95 * fade * power)[:, None]
    f.light("serve", menu[st["pick"] % 6], 0.4 + 0.6 * float(st["glow"].max()))
