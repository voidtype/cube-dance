"""For never: a calendar with every page ripped out, and one rubber stamp.

"Für immer" is for ever; "Für Nimmer" is for never. So: DAYS, PAGES, TEARS and a STAMP.
Days: the four posts are a month. Each kick marks the next day across the frame, a bar is a row,
and spent days stay behind as faint blue carbon copy. The snare crosses out the corner lacing.
Pages: whole tilted sheets see-saw down through the cube, white on one side and carbon on the
other. In a breakdown that is all there is. In the drop each kick knocks them down a notch.
Stamp: every note of the hook slams one face of the cube in wet magenta, with NEVER cut
round its rim in morse, and the ink soaks away until the next.
The drop is one page torn in two in the dark: a ragged white diagonal splits, the white half flies
up, its carbon copy down, and a tilted magenta stamp block bangs from corner to opposite corner on
the kicks, leaving a blue outline where it was. The second is the calendar run backwards: two
magenta halves fly in from the far corners to mend the page, across a leaning carbon beam that turns
a notch a kick and flares white only where the paper cuts it.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, box as crate, inside, skin, turned

API = 1
SONG = {"title": "Für Nimmer", "artist": "ATRIP", "bpm": 137, "seconds": 239}
SWATCHES = {"paper": "#fff1dc", "never": "#ff0090", "carbon": "#1226c8"}
KNOBS = {"stamp": Knob(1.0, 0, 1.5), "pages": Knob(1.0, 0, 1.5), "ink": Knob(1.0, 0.4, 2.5)}
PADS = {"rip": Pad("fire", "paper"), "stamp": Pad("fire", "never")}

MORSE = "-. . ...- . .-."  # N E V E R
STAMPS = (0, 3, 1, 2, 4)  # five letters, five faces: front, right, back, left, top

CORNERS = np.array([(1, 1, 1), (-1, -1, -1), (-1, 1, 1), (1, -1, -1),
                    (1, 1, -1), (-1, -1, 1), (-1, 1, -1), (1, -1, 1)]) * 0.95  # each pair is opposite


def _never():
    """The word as on and off units, with a word gap after it."""
    word = "000".join("0".join("111" if m == "-" else "1" for m in letter) for letter in MORSE.split())
    return np.array([int(c) for c in word + "0000000"], np.float32)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    word = _never()

    def rim(u, v):
        """0 to 4 round the edge of a square."""
        return np.where(np.abs(u) > np.abs(v), np.where(u > 0, 0.5 + v / 2, 2.5 - v / 2),
                        np.where(v > 0, 1.5 - u / 2, 3.5 + u / 2)) % 4

    sides = ((z, x, y), (-z, x, y), (-x, z, y), (x, z, y), (y, x, z))
    faces = []
    for out, u, v in sides:
        idx = np.flatnonzero(out > 0.86)
        way = rim(u[idx], v[idx])
        faces.append((idx, word[(way / 4 * len(word)).astype(int) % len(word)], v[idx], u[idx]))
    saw = np.abs(((x - z) * 1.3 + 0.4 * y) % 1.0 - 0.5) * 4 - 1  # big teeth, so each strip is cut clean
    ragged = 0.13 * saw + 0.05 * np.sin(7 * y + 3 * x)
    return {
        "hero": Hero("lead", 380, 1000), "score": Score(), "at": at, "faces": faces, "word": word,
        "row": np.minimum(7, ((1 - at.up) * 8).astype(int)), "cell": (1 - at.up) * 8 % 1.0,
        "loop": rim(x, z) / 4, "rail": ~at.post & (np.abs(y) > 0.86), "ragged": ragged,
        "slant": (x + 0.9 * y + 0.5 * z) / 2.4, "cross": np.asarray(cube.diagonals),
        "pages": [], "stamps": [], "next": 0, "day": -1, "thump": 0.0, "snap": 0.0, "scroll": 0.0,
        "wait": 0.0, "rip": 999.0, "bang": 0, "reel": np.zeros(4), "swap": 0, "end": 0.0,
    }


def render(f, rgb):
    st, k, c = f.state, f.knob, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, span = s.ear, s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    beats = f.dt / span
    if f.discontinuity:
        st["pages"].clear(), st["stamps"].clear()
        st["day"], st["rip"], st["wait"] = -1, 999.0, 0.0
    alive = min(1.0, 3 * f.energy)
    undone = s.drops >= 2  # the calendar runs backwards
    ending = f.track and f.track.phrase and f.track.phrase.kind == "outro"
    st["end"] += (bool(ending) - st["end"]) * (1 - np.exp(-beats / 2))
    storm, drive = s.storm * (1 - st["end"]), s.drive  # the end is bare days again
    paper, ink = (c["never"], c["paper"]) if undone and storm > 0.3 else (c["paper"], c["never"])
    calm = 1 - drive
    scene = ((2, 1, 0, 3) if undone else (0, 1, 2, 3))[s.scene % 4]
    st["thump"] = 1.0 if ear.beat else st["thump"] * np.exp(-beats / 0.30)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.35)
    thump = st["thump"]
    if s.drop and st["rip"] > 96 or f.pad["rip"].pressed:  # one page a chorus
        st["rip"], st["bang"] = 0.0, 0
        st["pages"].clear(), st["stamps"].clear()
    elif ear.beat and st["rip"] > 0.5:
        st["bang"] += 1
    st["rip"] += beats
    rip = st["rip"]
    torn = rip < 8 and drive > 0.3
    if ear.beat and drive > 0.4:
        st["day"] += 1
    day = max(0, st["day"]) % 32

    # --- days: a kick marks one, a bar is a row, eight bars are a month ----------------------
    plain = drive * (1 - storm)
    if plain > 0.02 and st["day"] >= 0:
        number = st["row"] * 4 + g.quarter
        box = g.post * (st["cell"] > 0.12) * (st["cell"] < 0.88)
        today = box * (number == day)
        rgb += c["paper"] * (today * (0.25 + 1.0 * thump) * plain)[:, None]
        rgb += c["carbon"] * (box * (number < day) * (number >= day - 9) * 0.42 * plain)[:, None]
        if st["day"] >= 32:  # from the second month on, the snare crosses things out
            rgb += c["never"] * (st["cross"] * st["snap"] * 0.8 * plain)[:, None]
            week = np.abs(st["loop"] * 4 - (day % 4 + 0.5)) < 0.42
            rgb += c["carbon"] * (st["rail"] * week * (g.y < 0) * (0.2 + 0.7 * thump) * plain)[:, None]

    # --- pages: whole sheets, see-sawing down ------------------------------------------------
    st["wait"] -= beats
    leaf = day == 0 and ear.beat and st["day"] > 0
    if leaf and storm < 0.5 or st["wait"] < 0 and alive > 0.4 and not torn and (calm > 0.5 or storm > 0.5 and scene == 0):
        hurry = max(0.0, 1 - s.togo / 24)
        st["wait"] = 2.0 if storm > 0.5 else 5.0 - 3.5 * hurry
        spin = f.cube.rng.random() * 2 * np.pi
        st["pages"] = st["pages"][-2:] + [[0.0, f.cube.rng.random() * 6.28, np.cos(spin), np.sin(spin)]]
    hurry = 1 + 1.5 * max(0.0, 1 - s.togo / 24)
    fall = 1.1 * thump if storm > 0.5 else 0.115 * hurry
    show = k["pages"] * alive * (1 - 0.65 * st["end"]) * (1.0 * calm + (0.75 if scene == 0 else 0.42) * storm + 0.6 * plain)
    for page in st["pages"]:
        page[0] += beats * fall * (1 + 0.5 * np.sin(2 * page[1]))
        page[1] += beats * way * (1.5 if storm > 0.5 else 0.75)
        low = 1.25 - 2.5 * page[0]
        if undone and storm > 0.3:
            low = -low
        tilt = 0.75 * np.sin(page[1])
        gap = np.abs(g.y - low - tilt * (g.x * page[2] + g.z * page[3]))
        sheet = np.clip((1.8 - 0.5 * storm) - gap / 0.10, 0, 1) * np.clip(5 * (1.15 - page[0]), 0, 1)
        face = 0.5 + 0.5 * np.tanh(3 * np.cos(page[1]))  # which side we see
        rgb += (paper * (0.25 + 0.75 * face) + c["carbon"] * (1.1 * (1 - face))) * (sheet * show)[:, None]
    st["pages"] = [p for p in st["pages"] if p[0] < 1.16]
    # The word itself, very faint, creeping round the top of a breakdown
    st["scroll"] += way * beats * (0.012 + 0.10 * storm * thump)
    size = len(st["word"])
    if calm > 0.3 or storm > 0.3 and scene == 3:
        there = st["word"][((st["loop"] + st["scroll"]) * size).astype(int) % size] * (g.y > 0)
        back = st["word"][((st["loop"] - st["scroll"]) * size).astype(int) % size] * (g.y < 0)
        rgb += c["carbon"] * (st["rail"] * there * 0.5 * calm * alive)[:, None]
        if scene == 3:  # and shouted, one way above and the other below
            rgb += paper * (st["rail"] * (there + back) * storm * (0.22 + 0.55 * thump))[:, None]

    # --- the storm's other rooms ---------------------------------------------------------------
    if storm > 0.02 and not torn:
        if scene == 1:  # the years go by: four reels of days, each kick turns one of them
            if ear.beat:
                st["swap"] = (st["swap"] + (3 if undone else 1)) % 4
            st["reel"][st["swap"]] += way * beats * 3.2 * thump * (-1 if undone else 1)
            turn = (g.up * 4 + st["reel"][g.quarter]) % 4
            box = (turn % 1 > 0.14) * g.post
            today = box * (turn < 1)
            hot = (g.quarter == st["swap"]) * thump
            rgb += paper * (today * storm * (0.35 + 0.65 * hot))[:, None]
            rgb += c["carbon"] * (box * (turn >= 1) * (g.quarter == st["swap"]) * storm * 0.6)[:, None]
        elif scene == 2:  # a side a bar: a blank sheet, torn off from the top over four beats
            bar = (ear.beats // 4) % 4
            idx, _, v, u = st["faces"][(0, 3, 1, 2)[bar]]
            line = 1.2 - 0.6 * (ear.beats % 4 + 1 - thump)
            left = line + 0.3 * u + st["ragged"][idx] - v
            left = -left if undone else left
            rgb[idx] += paper * (np.clip(left * 9, 0, 1) * 0.42 * storm)[:, None]
            rgb[idx] += c["paper"] * (np.exp(-np.square(left / 0.08)) * 0.9 * storm)[:, None]
        # Carbon paper underneath, pressed by the kick
        rgb += c["carbon"] * (g.corner * (g.y < 0) * 0.55 * thump * storm)[:, None]
        rgb += ink * (st["cross"] * st["snap"] * 0.45 * storm)[:, None]

    # --- the rip -------------------------------------------------------------------------------
    # The last beat before a drop is a missing page: nothing on it at all
    gone = 0.0 if s.togo < 1 and s.since > 16 else 1.0
    rgb *= (1 - 0.5 * h.shine) * s.light * gone
    if torn:
        fade = np.clip(8 - rip, 0, 1)
        jump = st["bang"] + 1 - thump  # everything here moves in kicks
        far = min(1.0, jump / 7)
        off = 0.80 * (1 - far) if undone else 1.15 * far
        tear = st["slant"] + st["ragged"]
        upper, lower = (np.clip((0.12 - np.abs(tear - side * off)) * 25, 0, 1) for side in (1, -1))
        if undone:  # a carbon beam, white only where the paper goes through it
            shape = crate(turned(f.cube.xyz, np.pi / 4 + jump * np.pi / 8, 0.95), 0.65, 3.0, 0.65)
            beam = inside(shape)
            sheet = np.maximum(upper, lower)
            rgb += c["never"] * (sheet * 0.75 * fade)[:, None]
            rgb += c["carbon"] * (beam * (0.5 + 0.7 * thump) * fade)[:, None]
            rgb += c["paper"] * (beam * sheet * 1.2 * fade)[:, None]
        else:
            rgb += c["paper"] * (upper * 0.95 * fade)[:, None]
            rgb += c["carbon"] * (lower * (1 - upper) * 1.1 * fade)[:, None]
            for ago in (1, 0):
                n = st["bang"] - ago
                if n < 0:
                    continue
                at = CORNERS[n % 8]
                shape = crate(turned(f.cube.xyz, 0.35, 0.25, 0.3, at), 0.85, 0.7, 0.85)
                if ago:
                    rgb += c["carbon"] * (skin(shape, 0.14) * 0.9 * fade)[:, None]
                else:
                    block = inside(shape) * fade
                    rgb *= (1 - block)[:, None]
                    rgb += c["never"] * (block * (0.4 + 0.7 * thump))[:, None]

    # --- the stamp --------------------------------------------------------------------------------
    if h.note or f.pad["stamp"].pressed:
        st["stamps"] = st["stamps"][-3:] + [[0.0, STAMPS[st["next"] % 5]]]
        st["next"] += way or 1
    for i, one in enumerate(st["stamps"]):
        newest = one is st["stamps"][-1]
        one[0] += beats * (0.4 if newest and h.on else 1.0 if newest else 2.5)
        idx, word, _, _ = st["faces"][one[1]]
        hit, wet = np.exp(-one[0] / 0.28), np.exp(-one[0] / ((0.45 + 0.5 * storm) * k["ink"]))
        if wet < 0.03:
            continue
        cut = word  # only the letters print
        solid = np.maximum(cut, hit * storm * (not torn))  # only a chorus has the whole pad hit
        glow = (solid * wet * k["stamp"] * alive * s.hero_light * gone * (1.5 if newest else 0.4) * (0.55 + 0.45 * max(storm, drive)) * (1 - 0.4 * st["end"]))
        rgb[idx] = rgb[idx] * (1 - 0.8 * wet * (not torn)) + (ink + (c["paper"] - ink) * (0.30 * hit**3)) * glow[:, None]
    f.light("stamp", c["never"], 0.2 + 0.8 * h.shine)
    f.light("rip", c["paper"], 0.2 + 0.8 * max(0.0, 1 - s.togo / 16))
