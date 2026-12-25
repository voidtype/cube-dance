"""Nightfall is drawn down over a street, and one person keeps a lamp on.

The lamp is the singer: a single low corner, the only orange thing in a blue world. It reaches along
its three edges as far as the voice does, and every syllable sends a moth of light off down the frame.
Intro: the street's windows are lit, and a blue curtain comes down a notch a beat, putting out each
one its hem passes. Breakdown: the hem hangs and sways while a small pair of owl's eyes glides and blinks.
The drop: two huge eyes snap open in neighbouring top corners, stare, and look round the cube, while
wings beat below them, down on the kick and up on the snare. Then the curtains pull shut and open,
and the windows gossip. In the second drop the street answers: more lamps come on, one corner at a time.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "The Nightfall", "artist": "Technimatic/Jono McCleery", "bpm": 174, "seconds": 270}
SWATCHES = {"dusk": "#1230e0", "hem": "#a9d8ff", "lamp": "#ff7a12", "flame": "#ffd9a0",
            "eye": "#d9ff2e", "wing": "#7f8cff", "pane": "#4fc4ff"}
KNOBS = {"lamp": Knob(1.0, 0, 1.4), "night": Knob(1.0, 0.2, 1.4)}
PADS = {"stare": Pad("hold", "eye"), "lights out": Pad("hold", "dusk")}
LAMP = 5                      # the corner she sits in
STARE = ((3, 7), (7, 6), (6, 2), (2, 3))  # neighbouring top corners
STREET = (0, 4, 1)            # the other low corners, in the order they answer
PANES = 6


def setup(cube):
    at = Place(cube)
    q = np.stack((at.x, at.y, at.z), 1)
    along = q[np.arange(cube.n), np.abs(q).argmin(axis=1)]
    slot = (along + 1) / 2 * PANES
    pane = np.clip(slot.astype(int), 0, PANES - 1)
    count = 12 * PANES
    rng = cube.rng
    gaps = at.gaps * 2.6
    ways = [cube.route(LAMP, LAMP ^ b) for b in (4, 1, 2)]
    on = [cube.route(LAMP ^ b, LAMP ^ b ^ c) for b, c in ((4, 1), (1, 2), (2, 4))]
    return {"hero": Hero("voice", 250, 900), "score": Score(), "at": at, "along": along,
            "glass": cube.edges & (np.abs(slot % 1 - 0.5) < 0.31), "pane": at.edge * PANES + pane,
            "rank": rng.random(count), "rows": rng.integers(0, 4, count), "gaps": gaps,
            "ways": list(zip(ways, on)), "moths": [], "next": 0, "reach": 0.3, "hem": 1.0,
            "notch": 1.0, "pair": 0, "open": 0.0, "wing": 0.6, "goal": 0.6, "turn": 0.0,
            "shut": 0.0, "pull": 0.0, "shift": 0, "glide": 0.0, "blink": 9.0, "dark": 0.0}


def eyes(st, pair, wide, pupil, lids):
    """Two round eyes in the lacing of two corners. ``lids`` 0 shut, 1 open."""
    out = np.zeros(st["at"].n, np.float32)
    y = st["at"].y * 1.3
    for c in pair:
        d = st["gaps"][:, c]
        out += (d < wide) * (d > pupil) * (np.abs(y - 1.3 + wide * 0.45) < wide * 1.5 * lids)
    return out


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, g = st["hero"], st["at"]
    if f.discontinuity:
        st["moths"].clear()
        st.update(hem=1.0, open=0.0)
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    night, storm = k["night"] * alive, float(np.clip((s.storm - 0.58) / 0.3, 0, 1))  # verses don't count

    def ease(name, to, over):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / over))
        return st[name]

    def add(mask, colour, much=1.0):
        if much > 0.004:
            rgb[:] += (mask * much).astype(np.float32)[:, None] * colour

    far = (f.track.progress or 0) if f.track else 0  # in case we were mixed in late
    second = s.drops >= 2 or s.drops == 1 and far > 0.6
    early = s.drops == 0 and far < 0.45
    # --- the street before dark: windows, and the hem that puts them out -----------------
    calm = 1 - storm
    lit = st["rank"][st["pane"]]
    if early:
        goal = max(0.06, 1 - 0.94 * (s.opened // 2 * 2) / 176)
    else:
        goal = 0.62 + 0.16 * np.sin(0.13 * f.t)
    hem = ease("hem", goal, 0.25 if early else 3.0)
    if calm > 0.02:
        sway = 0.05 if early else 0.20
        line = hem + sway * np.sin(1.9 * g.x + 1.3 * g.z + 0.5 * f.t)
        below = g.up < line
        if early:
            flick = 1 - 0.75 * ear.crack * (st["rows"][st["pane"]] == ear.beats % 4)
            add(st["glass"] * (lit < 0.42) * below * flick, c["pane"], 0.62 * night * calm)
        edge = np.abs(g.up - line)
        add((edge < 0.03) * g.post, c["hem"], (0.5 + 0.5 * ear.thump) * night * calm)
        # Folds hang above the hem, deep blue cloth, darker toward the rail
        fold = (0.35 + 0.65 * (g.lane < 0.55)) * g.post * ~below
        add(fold * np.clip(1 - (g.up - line) * 1.6, 0.15, 1), c["dusk"], (0.60 + 0.35 * ear.rumble) * night * calm)

    # A small owl goes by in the breakdown, two eyes on the rails
    quiet = calm * (1 - s.drive) * (not early or s.calm > 6)
    st["blink"] += beats
    if st["blink"] > 11:
        st["blink"] = 0.0
    st["glide"] += beats / 40
    if quiet > 0.02:
        where = (g.around - st["glide"] + 0.5) % 1 - 0.5
        lids = 0.0 if st["blink"] < 0.5 else 1.0
        perch = (g.y > 0.9) * (np.abs(np.abs(where) - 0.034) < 0.017)
        add(perch * lids, c["eye"], quiet * night)

    # --- the night itself ------------------------------------------------------------
    if s.drop:
        st["pair"], st["open"], st["goal"] = 0, 0.0, -0.6
    if ear.beat and storm > 0.3 and s.since > 2 and ear.beats % 4 == 0:
        st["pair"] = (st["pair"] + (3 if second else 1)) % 4
        st["open"] = 0.0
    if ear.kick:
        st["goal"], st["pull"] = -0.62, 1.0
        st["shift"] += 1
    if ear.snap:
        st["goal"], st["pull"] = 0.62, 0.25
        st["shift"] += 1
    ease("open", 1.0, 0.13)
    ease("wing", st["goal"], 0.22)
    ease("shut", st["pull"], 0.28)
    st["turn"] += beats * (np.pi / 32) * (-1 if second else 1)
    if storm > 0.02:
        part = s.scene % 4
        scene = ((2, 0, 1, 0) if second else (0, 1, 0, 2))[part] if s.since > 16 else 0
        much = storm * night
        if scene == 0:  # wings: a leading edge and three feathers trailing it
            p = turned(f.cube.xyz, yaw=st["turn"] + 0.4, at=(0, -0.1, 0))
            angle = np.arctan2(p[:, 1], np.abs(p[:, 0]))
            trail = (angle - st["wing"]) * (1 if st["goal"] < 0 else -1)
            add(np.abs(trail) < 0.075, c["hem"], much)
            add((trail > 0.12) * (trail < 0.80) * (trail % 0.17 < 0.115) * np.clip(1.15 - 0.9 * trail, 0, 1),
                c["wing"], 0.85 * much)
        elif scene == 1:  # curtains on their rails, gathered into the corners and pulled shut
            q = (1 - np.abs(st["along"])) / (0.12 + 0.88 * st["shut"])
            rail = f.cube.rails
            add(rail * (g.y > 0) * (q < 1) * (q * 5 % 1 < 0.5), c["dusk"], 1.0 * much)
            add(rail * (g.y > 0) * (np.abs(q - 1) < 0.07), c["hem"], much)
            drop = 1 - 0.8 * st["shut"]
            add(g.post * (g.up > drop), c["dusk"], 0.6 * much)
            add(g.post * (np.abs(g.up - drop) < 0.025), c["hem"], much)
        else:  # the windows gossip: a quarter of them at once, passed on by each hit
            on = (st["rows"][st["pane"]] == st["shift"] % 4) * st["glass"]
            warm = second * (lit < 0.5)
            add(on * ~np.asarray(warm, bool), c["pane"], (0.4 + 0.6 * max(ear.thump, ear.crack)) * much)
            add(on * warm, c["lamp"], 0.8 * much)
    # The stare
    look = max(storm if s.since < 64 or s.scene % 2 == 0 else 0.0, float(f.pad["stare"].held))
    if look > 0.02:
        pupil = 0.16 + 0.20 * ear.rumble
        add(eyes(st, STARE[st["pair"]], 0.78, pupil, st["open"]), c["eye"], look * max(night, 0.4))
    if second and storm > 0.02:  # neighbours put theirs on
        for n in range(min(3, 1 + int(s.scene))):
            d = st["gaps"][:, STREET[n]]
            add(d < 0.50 + 0.25 * ear.thump, c["lamp"], 0.75 * storm * night)

    # --- the lamp, with a pool of darkness kept round it ------------------------------------
    d = st["gaps"][:, LAMP]
    rgb *= s.light * (1 - ease("dark", float(f.pad["lights out"].held), 0.3))
    reach = ease("reach", 0.34 + 0.16 * storm + 1.25 * h.level * h.shine, 0.18)
    rgb *= np.where(d < reach + 0.22, 0.0, 1 - 0.3 * h.shine)[:, None]
    if h.note:
        st["moths"] = st["moths"][-5:] + [[0.12, st["next"] % 3]]
        st["next"] += 1
    glow = k["lamp"] * s.hero_light * (0.35 + 0.65 * max(h.shine, h.level))
    inner = np.clip(1 - d / 0.45, 0, 1)[:, None]
    rgb += (d < reach)[:, None] * (c["lamp"] + (c["flame"] - c["lamp"]) * inner) * glow
    for moth in st["moths"]:
        moth[0] += beats * 0.5
        leg = int(moth[0])
        if leg < 2:
            lights, far = st["ways"][moth[1]][leg]
            near = np.abs(far - moth[0] % 1) < 0.035
            rgb[lights[near]] += c["flame"] * (k["lamp"] * s.hero_light * (1 - 0.4 * moth[0]))
    st["moths"] = [m for m in st["moths"] if m[0] < 2]
