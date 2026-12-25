"""A New York corner at night, run by its own pedestrian signal. The voice is a shop-window mannequin in hot
pink, bent round the frame, who snaps to a new pose on her syllables and freezes there. She's a neon outline in
the intro, a figure on a pole in the verse and full width in the chorus. DON'T WALK: a yellow cab laps the street
and a red-orange countdown burns away along the top; in the second verse her lilac reflection answers from across
the street. Breakdowns are one grate breathing steam while she breaks into dashes that step along with each note.
One black beat, then WALK: the zebra crossing slams through the whole cube and strides off left foot, right foot,
gives way to rush hour, and comes back as a diagonal scramble that turns yellow where the two crossings meet. The
second drop is the Checker cab itself: the cube packed with yellow and white squares, which shuts down on the beat to a
tilting belt with white rims. She runs white-hot wherever a square is on her. What's left at the end is one ribbon.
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
    xyz = cube.xyz.astype(np.float32)
    outline = np.sort(np.abs(xyz), axis=1)[:, 1] > 1.26  # only the outermost tubes of the truss
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "figures": _figures(cube) > 0, "xyz": xyz,
            "block": _block(cube, at), "street": at.up < 0.13, "roof": at.up > 0.87, "outline": outline,
            "pole": outline | at.post, "run": xyz.sum(axis=1), "squares": np.floor(xyz / 0.44 + 0.5).astype(int).sum(axis=1),
            "post": 0, "shape": 0, "old": (0, 1), "age": 9.0, "stay": 0.0, "feet": np.zeros(2), "foot": 0,
            "cab": 0.0, "go": 0.0, "puffs": np.linspace(0, 1, 4), "grate": 2, "flip": 0, "turn": 0.0, "beat": 0.0,
            "misty": False, "firm": 0.0, "notes": 0, "slide": 0.0}


def _cab(rgb, s, c, where, way, power, on):
    """A hard yellow block on the rails ``on``: lamps in front, tail lights behind, checks along its side."""
    ahead = ((s["block"] - where + 2) % 4 - 2) * way
    body = on & (np.abs(ahead) < 0.34)
    band = (np.floor(ahead * 14).astype(int) % 2 == 0) & (np.abs(ahead) < 0.16)
    rgb[body] = c["cab"] * power
    rgb[body & band] = c["cab"] * 0.08 * power
    rgb[on & (ahead >= 0.34) & (ahead < 0.44)] = c["paint"] * power
    rgb[on & (ahead <= -0.34) & (ahead > -0.42)] = c["stop"] * power
    beam = on & (ahead >= 0.44) & (ahead < 0.62)
    rgb[beam] = np.maximum(rgb[beam], c["paint"] * (0.25 * power))
    return body


def _crossing(rgb, st, c, s, power):
    """WALK. White bars through the whole cube: one half of it steps, then the other."""
    g, p = st["at"], st["xyz"]
    wide = 0.5 if s.since < 1 else 0.44 if s.since < 4 else 0.3
    bar = p[:, 2] / 1.04 - np.where(g.x < 0, st["feet"][0], st["feet"][1])
    rgb[((bar + wide / 2) % 1.0 < wide) & (np.abs(g.x) > 0.12)] = c["paint"] * power


def _scramble(rgb, st, c, power):
    """Everyone crosses at once: two diagonal crossings walking through each other, yellow where they meet."""
    p = st["xyz"]
    one = ((p[:, 0] + p[:, 2] + 0.5 * p[:, 1]) / 2.0 - st["feet"][0]) % 1.0 < 0.26
    two = ((p[:, 0] - p[:, 2] + 0.5 * p[:, 1]) / 2.0 + st["feet"][1]) % 1.0 < 0.26
    rgb[one] = c["paint"] * power
    rgb[two] = c["stop"] * (0.7 * power)
    rgb[one & two] = c["cab"] * power


def _rush(rgb, st, c, power):
    """Rush hour: cabs both ways on the street, one overhead, and headlights sweeping the posts."""
    turn = st["cab"] * np.pi / 2
    beam = np.abs(st["xyz"][:, 0] * np.cos(turn) + st["xyz"][:, 2] * np.sin(turn)) < 0.13
    rgb[beam] = c["paint"] * power
    _cab(rgb, st, c, (st["cab"] + 1) % 4, 1, power, st["roof"])
    one = _cab(rgb, st, c, st["cab"], 1, power, st["street"])
    two = _cab(rgb, st, c, (2 - st["cab"]) % 4, -1, power, st["street"])
    rgb[one & two] = c["paint"] * power


def _checker(rgb, st, c, half, power, split=False):
    """The Checker cab's belt, tipping over a quarter every four beats, white below when split. Gives back its squares."""
    q = turned(st["xyz"], 0.4 + st["turn"] * np.pi / 2, 0.75)[:, 1]
    lit = (np.abs(q) < half) & ((st["squares"] + st["flip"]) % 2 == 0)
    rgb[lit] = c["cab"] * power
    if split:
        rgb[lit & (q < 0)] = c["paint"] * power
    rgb[np.abs(np.abs(q) - half) < 0.045] = c["paint"] * power
    return lit


def _steam(rgb, st, c, beats, alive):
    """A street grate: hard-edged puffs that swell and thin out as they climb one post and curl over the roof."""
    st["puffs"] = (st["puffs"] + beats / 9) % 1.0
    gap = np.abs((st["block"] - st["grate"] + 2) % 4 - 2)
    climb = np.where(gap < 0.2, st["at"].up * 0.62, np.where(st["roof"], 0.62 + gap * 0.4, 9))
    for puff in st["puffs"]:
        rgb[np.abs(climb - puff * 1.1) < 0.03 + 0.05 * puff] = c["steam"] * alive * (1 - puff) ** 0.7
    rgb[st["street"] & (gap < 0.42) & (gap * 12 % 1 < 0.5)] = c["steam"] * alive * 0.5


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(age=9.0, stay=0.0, go=0.0, misty=False, firm=0.0)
    alive = min(1.0, 4 * f.energy)
    deck = bool(f.track and f.track.phrase)
    # With no deck to say where the chorus is, one lasts 96 beats and then the traffic gets 64
    turnout = deck or (s.since % 160 < 96 if s.drops else s.opened % 160 >= 96)
    walk = s.storm > 0.6 and turnout or s.since < 16 or f.pad["walk"].held
    second = s.drops >= 2 and s.drops % 2 == 0
    # The steam stays until the beat has been back for a bar
    st["firm"] = st["firm"] + beats if s.drive > 0.9 else 0.0
    st["misty"] = not walk and s.opened >= 8 and (s.drive < 0.4 or st["misty"] and st["firm"] < 4)
    misty = st["misty"]

    # --- the beat: feet, squares and engines
    st["beat"] = 1.0 if ear.beat else st["beat"] * np.exp(-beats / 0.45)
    if ear.beat:
        st["foot"] += 1
        st["flip"] ^= 1
        st["go"] = 1.0
    st["go"] *= np.exp(-beats / 0.6)
    goal = np.array([(st["foot"] + 1) // 2, st["foot"] // 2]) * 0.5
    st["feet"] += (goal - st["feet"]) * (1 - np.exp(-beats / 0.12))
    st["turn"] += (st["foot"] // 4 - st["turn"]) * (1 - np.exp(-beats / 0.25))
    st["cab"] = (st["cab"] + beats * f.knob["traffic"] * alive * (0.10 + 0.65 * st["go"])) % 4

    # --- the world
    duck = 1 - (0.15 if s.since < 16 else 0.4) * h.shine
    squares = None  # where the Checker belt is, for her to cross
    if walk:
        power = min(1.0, f.knob["crossing"] * alive * duck * (0.75 + 0.35 * st["beat"]))
        if s.since < 2:
            power = min(1.0, 1.25 * f.knob["crossing"]) * alive
        act = s.scene % 3
        if act == 1:
            _rush(rgb, st, c, max(power, 0.7 * alive))
        elif second:
            half = 1.7 if s.since < 1 else 1.15 if s.since < 2 else 0.85 if s.since < 4 else 0.55
            squares = _checker(rgb, st, c, half, power, s.since < 2)
        elif act == 0:
            _crossing(rgb, st, c, s, power)
        else:
            _scramble(rgb, st, c, power)
    elif misty:
        _steam(rgb, st, c, beats, alive)
        st["grate"] = (st["post"] + 2) % 4  # across the street from her
    else:
        if s.drops >= 2:  # what's left of the belt, one ribbon still turning
            squares = _checker(rgb, st, c, 0.12, 0.8 * alive * duck)
        intro = s.opened < 32 and not s.drops
        # Every eight bars the cab and the sign change places: elevated line, writing on the road
        high, low = ("street", "roof") if s.opened // 32 % 2 == 0 and s.opened >= 32 else ("roof", "street")
        if not intro:
            _cab(rgb, st, c, st["cab"], 1, alive, st[low])
        if s.drops < 2:
            # DON'T WALK: eight ticks on the roof rail burn away, over the last eight beats if the deck knows
            near = s.togo < 8
            left = np.ceil(s.togo) if near else 8 - st["foot"] % 8
            face = st["outline"] if near else (st["block"].astype(int) - st["foot"] // 8) % (2 if intro else 4) == 0
            tick = st["block"] % 1.0 * 8
            rgb[st[high] & face & (tick < left) & (tick % 1 < 0.62)] = c["stop"] * alive * duck * (0.45 + 0.55 * st["beat"])
    held = deck and not walk and s.togo < 1  # the street holds its breath
    rgb *= 0.0 if held else s.light

    # --- the hero: she strikes a pose, and holds it
    st["age"] += beats
    st["stay"] += beats
    strike = f.pad["strike"].pressed
    st["notes"] += h.note
    st["slide"] += (st["notes"] - st["slide"]) * (1 - np.exp(-beats / 0.15))
    if strike or s.drop or h.note and st["age"] > (6 if misty else 0.6):
        st["old"] = (st["post"], st["shape"])
        if st["stay"] > 8 or s.drop:
            st["post"], st["stay"] = (st["post"] + (1 if s.scene % 2 else 3)) % 4, 0.0
        st["shape"] = (st["shape"] + 1 + int(h.pitch * 3.99)) % 6
        st["age"] = 0.0
    landed = s.since < 1
    sung = h.shine * (0.65 + 0.35 * h.level)
    if s.opened < 32 and not s.drops and st["age"] < 1.5:
        sung = max(sung, 0.8)  # the opening is so thin that each pose has to ring for a moment
    show = max(sung, 1.0 if landed else 0, 0.9 if strike else 0) * f.knob["pose"] * (1.0 if landed else s.hero_light) * alive
    if show > 0.01:
        # How much of her there is: neon outline, a figure on a pole, or all of her
        body = True if walk else st["outline"] if held or s.opened < 32 and not s.drops else st["pole"]
        if misty:
            body = body & ((st["run"] / 0.65 - st["slide"] * 0.5) % 1.0 < 0.42)
        ghost = max(0.0, 1 - st["age"] / 0.3) * 0.35 * show
        if ghost > 0 and not landed:
            rgb += (st["figures"][st["old"]] & body)[:, None] * (c["steam"] * ghost)
        if s.drops == 1 and not (walk or misty or held):  # the shop window answers with the pose she just left
            glass = st["figures"][(st["post"] + 2) % 4, st["old"][1]] & st["outline"]
            rgb[glass] = np.maximum(rgb[glass], c["steam"] * show)
        on = st["figures"][st["post"], st["shape"]] & body
        snap = np.exp(-st["age"] / 0.25)
        pink = c["pose"] + (1 - c["pose"]) * 0.45 * snap
        rgb[on] = rgb[on] * (1 - min(1, show)) + pink * show * (0.75 + 0.25 * snap)
        if squares is not None:
            rgb[on & squares] = (0.35 * c["pose"] + 0.65) * min(1, show)
    np.clip(rgb, 0, 1, out=rgb)
