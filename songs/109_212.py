"""A New York corner at night, run by its own pedestrian signal. The voice is a shop-window mannequin in hot
pink: a hard angular figure bent round the frame (spine on a post, arms and legs on the rails) that snaps to a
new pose on her syllables and freezes there. While the sign says DON'T WALK, a yellow cab with white headlights and
red tail lights laps the street and a red-orange countdown burns away along the top; breakdowns are one grate
breathing lilac steam up a post. The drop is WALK: the zebra crossing stands up through the whole cube, laid
down bar by bar, and strides forward left foot, right foot. The second drop is the Checker cab itself, a tilted
belt of yellow squares that swap on the beat while two cabs run opposite ways.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "212", "artist": "Azealia Banks/Lazy Jay", "bpm": 126, "seconds": 204}
SWATCHES = {"pose": "#ff1478", "cab": "#ffb400", "paint": "#dce8ff", "stop": "#ff2a08", "steam": "#7a62e0"}
KNOBS = {"pose": Knob(1.0, 0, 1.4), "traffic": Knob(1.0, 0.3, 2.0), "crossing": Knob(0.8, 0.2, 1.1)}
PADS = {"walk": Pad("hold", "paint"), "strike": Pad("fire", "pose")}
STREET, ROOF = (0, 1, 5, 4), (2, 3, 7, 6)  # corners in order round the block


def _figures(cube):
    """Six poses on each of the four posts, as brightness per light."""
    def limb(out, a, b, to=1.0):
        pixels, along = cube.route(a, b)
        out[pixels[along <= to]] = 1

    figures = np.zeros((4, 6, cube.n), np.float32)
    for i in range(4):
        n, p = (i + 1) % 4, (i - 1) % 4
        foot, head = STREET[i], ROOF[i]
        for k, out in enumerate(figures[i]):
            if k not in (1, 5):
                limb(out, foot, head)
            if k == 0:    # one arm out and the wrist dropped, one leg back
                limb(out, head, ROOF[n]), limb(out, ROOF[n], STREET[n], 0.45), limb(out, foot, STREET[p], 0.5)
            elif k == 1:  # shoulders: a wide T with no legs
                limb(out, head, foot, 0.5), limb(out, head, ROOF[n], 0.6), limb(out, head, ROOF[p], 0.6)
            elif k == 2:  # a sharp Z
                limb(out, head, ROOF[p], 0.65), limb(out, foot, STREET[n], 0.65)
            elif k == 3:  # a deep lunge, knee up
                limb(out, foot, STREET[n]), limb(out, STREET[n], ROOF[n], 0.3), limb(out, head, ROOF[p], 0.4)
            elif k == 4:  # both to one side, like a bracket
                limb(out, head, ROOF[n], 0.55), limb(out, foot, STREET[n], 0.55)
            else:         # arm over the head and down the other side
                limb(out, head, foot, 0.7), limb(out, head, ROOF[p]), limb(out, ROOF[p], STREET[p], 0.4)
    return figures


def _block(cube, at):
    """How far round the block each light is, 0 to 4 in the order of STREET."""
    x, z = at.x, at.z
    side = np.where(np.abs(x) >= np.abs(z), np.where(x < 0, 0, 2), np.where(z > 0, 1, 3))
    along = np.choose(side, [z, x, -z, -x])
    return ((side + (along + 1) / 2) % 4).astype(np.float32)


def setup(cube):
    at = Place(cube)
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "figures": _figures(cube),
            "xyz": cube.xyz.astype(np.float32), "block": _block(cube, at), "street": at.up < 0.13, "roof": at.up > 0.87,
            "post": 0, "shape": 0, "old": (0, 1), "age": 9.0, "stay": 0.0, "feet": np.zeros(2), "foot": 0,
            "cab": 0.0, "go": 0.0, "puffs": np.linspace(0, 1, 4), "grate": 2, "flip": 0, "turn": 0.0, "beat": 0.0}


def _cab(rgb, s, c, where, way, power):
    """A hard yellow block on the street: lamps in front, tail lights behind, a roof sign over it."""
    ahead = ((s["block"] - where + 2) % 4 - 2) * way
    on = s["street"]
    body = on & (np.abs(ahead) < 0.34)
    band = (np.floor(ahead * 14).astype(int) % 2 == 0) & (np.abs(ahead) < 0.16)
    rgb[body] = c["cab"] * power
    rgb[body & band] = c["cab"] * 0.08 * power
    rgb[on & (ahead >= 0.34) & (ahead < 0.44)] = c["paint"] * power
    rgb[on & (ahead <= -0.34) & (ahead > -0.42)] = c["stop"] * power
    beam = on & (ahead >= 0.44) & (ahead < 0.62)
    rgb[beam] = np.maximum(rgb[beam], c["paint"] * (0.25 * power))


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(age=9.0, stay=0.0, go=0.0)
    alive = min(1.0, 4 * f.energy)
    walk = s.storm > 0.5 or f.pad["walk"].held
    second = s.drops >= 2 and s.drops % 2 == 0

    # --- the beat: feet, squares and engines
    st["beat"] = 1.0 if ear.beat else st["beat"] * np.exp(-beats / 0.45)
    if ear.beat:
        st["foot"] += 1
        st["flip"] ^= 1
        st["go"] = 1.0
    st["go"] *= np.exp(-beats / 0.6)
    goal = np.array([(st["foot"] + 1) // 2, st["foot"] // 2]) * 0.5
    st["feet"] += (goal - st["feet"]) * (1 - np.exp(-beats / 0.12))
    st["cab"] = (st["cab"] + beats * f.knob["traffic"] * alive * (0.10 + 0.65 * st["go"])) % 4

    # --- the world
    duck = 1 - (0.25 if s.since < 16 else 0.5) * h.shine
    if walk:
        p, power = st["xyz"], f.knob["crossing"] * alive * duck * (0.6 + 0.4 * st["beat"])
        rush = s.scene % 2 == 1
        if second and not rush:
            # The Checker cab's belt: it tips over a quarter every four beats
            st["turn"] += (st["foot"] // 4 - st["turn"]) * (1 - np.exp(-beats / 0.25))
            q = turned(p, 0.4 + st["turn"] * np.pi / 2, 0.75)
            squares = np.floor(p / 0.44 + 0.5).astype(int).sum(axis=1) + st["flip"]
            belt = np.abs(q[:, 1]) < 0.62 * min(1.0, 0.35 + s.since / 2)
            rgb[belt & (squares % 2 == 0)] = c["cab"] * power
        elif not rush:
            # The crossing: bars through the cube, one half of it steps and then the other
            side, over = (g.x, p[:, 2]) if s.scene % 4 == 0 else (g.z, p[:, 0])
            bar = over / 1.04 - np.where(side < 0, st["feet"][0], st["feet"][1])
            laid = (1.35 - over) / 2.7 < 0.55 + s.since * 0.25  # bar by bar as it lands
            rgb[laid & ((bar + 0.22) % 1.0 < 0.44) & (np.abs(side) > 0.12)] = c["paint"] * power
        if rush or second:  # rush hour: cabs both ways, and a red light running over them
            _cab(rgb, st, c, st["cab"], 1, alive)
            _cab(rgb, st, c, (2 - st["cab"]) % 4, -1, alive)
        if rush:
            spot = ((st["block"] + st["cab"] * 2) % 2) < 0.3
            rgb[st["roof"] & spot] = c["stop"] * power
    else:
        if s.drive > 0.4 or s.opened < 8:
            _cab(rgb, st, c, st["cab"], 1, alive)
            # DON'T WALK: eight ticks on the roof rail burn away, over the last eight beats if the deck knows
            left = np.ceil(s.togo) if s.togo < 8 else 8 - st["foot"] % 8
            tick = st["block"] % 1.0 * 8
            face = (st["block"].astype(int) == st["foot"] // 8 % 4) | (s.togo < 8)
            rgb[st["roof"] & face & (tick < left) & (tick % 1 < 0.62)] = c["stop"] * alive * duck * (0.45 + 0.55 * st["beat"])
        else:
            # A steam grate: hard-edged puffs that swell and thin out as they climb one post and curl over the roof
            st["puffs"] = st["puffs"] + beats / 9
            if (st["puffs"] >= 1).any():
                st["puffs"] %= 1.0
            gap = np.abs((st["block"] - st["grate"] + 2) % 4 - 2)
            climb = np.where(gap < 0.2, g.up * 0.62, np.where(st["roof"], 0.62 + gap * 0.4, 9))
            for puff in st["puffs"]:
                on = np.abs(climb - puff * 1.1) < 0.03 + 0.05 * puff
                rgb[on] = c["steam"] * alive * (1 - puff) ** 0.7
            slot = st["street"] & (gap < 0.42) & (gap * 12 % 1 < 0.5)
            rgb[slot] = c["steam"] * alive * 0.5
        st["grate"] = (st["post"] + 2) % 4  # across the street from her
    rgb *= s.light

    # --- the hero: she strikes a pose, and holds it
    st["age"] += beats
    st["stay"] += beats
    strike = f.pad["strike"].pressed
    if strike or s.drop or h.note and st["age"] > 0.45:
        st["old"] = (st["post"], st["shape"])
        if st["stay"] > 8 or s.drop:
            st["post"], st["stay"] = (st["post"] + (1 if s.scene % 2 else 3)) % 4, 0.0
        st["shape"] = (st["shape"] + 1 + int(h.pitch * 3.99)) % 6
        st["age"] = 0.0
    show = max(h.shine, 1.0 if s.since < 1 else 0, 0.9 if strike else 0) * f.knob["pose"] * (1.0 if s.since < 1 else s.hero_light) * alive
    if show > 0.01:
        ghost = max(0.0, 1 - st["age"] / 0.3) * 0.35 * show
        if ghost > 0:
            rgb += st["figures"][st["old"]][:, None] * (c["steam"] * ghost)
        on = st["figures"][st["post"], st["shape"]] > 0
        snap = np.exp(-st["age"] / 0.25)
        rgb[on] = rgb[on] * (1 - min(1, show)) + (c["pose"] + (1 - c["pose"]) * 0.45 * snap) * show * (0.75 + 0.25 * snap)
    np.clip(rgb, 0, 1, out=rgb)
