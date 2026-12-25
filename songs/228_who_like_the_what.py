"""A quiz show that nobody is winning. Every syllable or stab of the hook is a contestant hitting a buzzer:
one podium (the foot of a post) slams on, and the next one comes from the other team, pink against cyan.

The intro is the thinking clock, twelve hard ticks round one square. In the breakdown the studio goes dark, two
searchlights argue over who gets the answer (gold only where they agree) and a question mark writes itself.
The first drop is giant WHAT? panels, a yellow question mark with a bouncing dot that jumps from side to side.
Later rounds are the tug of war, the three red strikes (crosses in the corners) and the prize wheel, which
clicks round, slows and pays out. Between rounds the stage empties and the teams race: pink runs the top ring, cyan
the bottom ring the other way, and a gold post slams shut whenever they pass. The second drop hits the jackpot, a
wheel of fat gold wedges; the third asks the question of a rival who answers it upside down, and its two crossed
wheels only pay out gold where they agree.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, cone, inside, turned

API = 1
SONG = {"title": "Who Like The What? - Extended Mix", "artist": "Andy C", "bpm": 174, "seconds": 201}
SWATCHES = {"pink": "#ff0a78", "cyan": "#00c8ff", "quiz": "#ffc400", "wrong": "#ff1200",
            "lamp": "#dfe6ff", "studio": "#2a10a0"}
ORDER = (0, 2, 1, 3)  # podiums take turns across the stage, so the teams always answer each other
ROUNDS = {1: (0, 1, 2, 3), 2: (3, 2, 0, 1), 0: (0, 3, 2, 1)}  # which game each drop opens with


def setup(cube):
    g = Place(cube)
    faces, marks, dots, clocks, draw, flips = [], [], [], [], [], []
    for n, u in ((g.z, g.x), (g.x, -g.z), (-g.z, -g.x), (-g.x, g.z)):
        face = n > 0.80
        faces.append(face)
        hook = face & ((g.y > 0.80) | (u > 0.80) & (g.y > -0.12) | (u < -0.80) & (g.y > 0.42))
        marks.append(np.flatnonzero(hook))
        # the same mark standing on its head, for the rival's answer
        flips.append(face & ((g.y < -0.80) | (u < -0.80) & (g.y < 0.12) | (u > 0.80) & (g.y < -0.42)
                             | (np.abs(u) < 0.24) & (g.y > 0.80)))
        # how far along the pen is: up the left, over the top, down the right
        pen = np.where(u < -0.80, (g.y - 0.42) * 0.5, np.where(u > 0.80, 1.3 - 0.5 * g.y, 0.3 + (u + 0.8) * 0.3))
        draw.append(np.clip(pen[hook] / 1.36, 0, 1))
        dots.append((face & (np.abs(u) < 0.24), g.y))
        clocks.append((np.arctan2(u, g.y) / (2 * np.pi)) % 1.0)
    posts = [np.flatnonzero((sx * g.x > 0.80) & (sz * g.z > 0.80)) for sx, sz in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    crosses = [np.intersect1d(np.asarray(c), np.flatnonzero(cube.diagonals)) for c in cube.corner]
    return {"hero": Hero("voice", 350, 1300), "score": Score(), "at": g, "faces": faces, "marks": marks, "flips": flips,
            "draw": draw, "dots": dots, "clocks": clocks, "posts": posts, "crosses": crosses,
            "wheel": np.arctan2(g.x, g.y) / (2 * np.pi) % 1.0,
            "cross": np.arctan2(g.z, g.y) / (2 * np.pi) % 1.0, "raging": False, "race": 0.0, "rope": (np.abs(g.y) > 0.80) & (np.abs(g.z) > 0.80),
            "turn": 0, "buzz": np.zeros(4), "tall": np.full(4, 0.5), "pull": 0.0, "aim": 0.0,
            "spin": 0.0, "sweep": 0.0, "pen": 0.0, "kick": 0.0, "snap": 0.0, "panel": 0, "beats": 0}


def question(rgb, s, face, tone, level, pen=1.0, hop=0.0):
    """A question mark on one side: a hook over the top and a dot that can jump."""
    idx, along = s["marks"][face], s["draw"][face]
    rgb[idx] += tone * (level * (along <= pen))[:, None]
    if pen >= 1:
        mask, y = s["dots"][face]
        rgb[mask & (y < -0.8)] += tone * (level * (1 - 0.6 * hop))


def race(rgb, s, c, g, crowd):
    """Pink runs the top ring and cyan the bottom ring the other way. A gold post slams shut where they pass."""
    lap = s["race"] / 8
    top, low = g.y > 0.80, g.y < -0.80
    for k in range(crowd):
        behind = (0.125 + lap + k / 2 - g.around) % 1.0
        ahead = (g.around - 0.125 + lap + k / 2) % 1.0
        for ring, gap, tone in ((top, behind, "pink"), (low, ahead, "cyan")):
            rgb[ring & (gap < 0.05)] += c[tone]
            rgb[ring & (gap > 0.065) & (gap < 0.16)] += c["studio"] * 0.8
    every = 4 // crowd
    since = s["race"] % every
    if since < 1 and s["race"] >= 1:
        lap = np.floor(s["race"] / every) * every / 8
        for k in range(crowd):
            away = np.abs((g.around - 0.125 - lap - k / 2 + 0.5) % 1.0 - 0.5)
            shut = np.abs(g.y) > 1 - 4 * since  # from both ends to the middle, then hard off
            rgb[g.post & (away < 0.06) & shut] = c["quiz"]


def render(f, rgb):
    s, c = f.state, f.colour
    h, g = s["hero"], s["at"]
    sc = s["score"].follow(f, h)
    ear, step = sc.ear, f.dt / sc.span
    if f.discontinuity:
        s["buzz"][:] = 0
        s.update(pull=0.0, pen=0.0, spin=0.0, beats=0, race=0.0, raging=False)
    alive = min(1.0, 3 * f.energy)
    s["kick"] = 1.0 if ear.kick or ear.beat else s["kick"] * np.exp(-step / 0.4)
    s["snap"] = 1.0 if ear.snap else s["snap"] * np.exp(-step / 0.45)
    s["sweep"] += step
    s["race"] += step
    if ear.beat:
        s["race"] = float(np.round(s["race"]))
        s["beats"] += 1
        if s["beats"] % (1 if sc.since < 16 else 2) == 0:
            s["panel"] = (s["panel"] + 1) % 4
    if sc.drop:
        s.update(beats=0, panel=0, spin=0.0, pull=0.0)
    # The hook stops and starts, so a gap of a bar or so never changes the game. A build between rounds does.
    calm = sc.calm > 5
    was, phrase = s["raging"], f.track.phrase if f.track else None
    if phrase:
        storming = sc.since < 20 or phrase.kind == "chorus" and not calm
    else:
        storming = sc.since < 20 or not calm and sc.storm > (0.35 if was else 0.72)
    s["raging"] = storming
    if was and not storming:
        s["race"] = 0.0
    slam, late = sc.since < 1, sc.drops and sc.drops % 3 == 0
    beat = s["beats"]

    if h.note:  # somebody hits a buzzer
        s["turn"] += 1
        who = ORDER[s["turn"] % 4]
        s["buzz"][who] = 1.0
        s["tall"][who] = 0.35 + 0.45 * float(np.clip(h.pitch, 0, 1))
        s["aim"] = float(np.clip(s["aim"] + (0.5 if who in (0, 3) else -0.5), -0.7, 0.7))
    newest = ORDER[s["turn"] % 4]
    for i in range(4):
        if not (h.on and i == newest and h.since < 1.5 * sc.span):
            s["buzz"][i] *= np.exp(-step / 0.45)

    if storming:
        opening = ROUNDS[sc.drops % 3] if sc.drops else (0, 1, 2, 3)
        game = opening[int(sc.scene) % 4]
        if game == 0:  # WHAT? panels
            face, hop = s["panel"], 1 - s["kick"]
            if slam:  # the whole studio asks at once, all of it gold
                for side in range(4):
                    rgb[s["marks"][side]] = c["quiz"]
                    rgb[s["dots"][side][0] & (g.y < -0.8)] = c["quiz"]
                    if late and side % 2:  # and by the third round, answers at once too
                        rgb[s["flips"][side]] = c["quiz"]
            else:
                question(rgb, s, face, c["quiz"], 0.65 + 0.35 * s["kick"], hop=hop)
                # the side across the stage asks it back, in the other team's colour
                other, loud = (face + 2) % 4, 0.5 + 0.5 * s["snap"]
                if late:  # by now they answer it upside down
                    rgb[s["flips"][other]] += c["pink"] * loud
                else:
                    question(rgb, s, other, c["pink"], loud, hop=1 - s["snap"])
                if sc.since < 8:  # the sides join in low down, clear of the gold
                    for side in (1, 3):
                        rgb[s["flips"][(face + side) % 4] & (g.y < -0.8)] = c["cyan"] * s["snap"]
        elif game == 1:  # tug of war along four ropes
            s["pull"] += (s["aim"] - s["pull"]) * (1 - np.exp(-step / 0.25))
            for sign in (-1, 1):
                rope = s["rope"] & (g.y * g.z * sign > 0)
                edge = s["pull"] * sign
                left = rope & (g.x < edge - 0.10)
                right = rope & (g.x > edge + 0.10)
                rgb[left] += c["pink"] * (0.4 + 0.6 * s["kick"])
                rgb[right] += c["cyan"] * (0.4 + 0.6 * s["snap"])
                rgb[rope & (np.abs(g.x - edge) < 0.07)] += c["lamp"]
        elif game == 2:  # one strike, two strikes, three strikes, out
            count = beat % 4
            base = (beat // 4) % 4
            top = (3, 7, 6, 2), (1, 5, 4, 0)
            ring = top[(beat // 4) % 2]
            for i in range(count + 1 if count < 3 else 3):
                level = 1.0 if i == count or count == 3 else 0.65
                at, glow = ring[(base + i) % 4], c["wrong"] * (level * (0.6 + 0.4 * s["kick"]))
                # the newest cross kicks four hard arms out along the frame
                reach = 0.18 + (0.27 * s["kick"] if i == count or count == 3 else 0.0)
                for corner in (at, at ^ 7):  # the far corner is struck out as well
                    rgb[g.gaps[:, corner] < reach] += glow * 0.7
                    rgb[s["crosses"][corner]] += glow
            if count == 3:  # the board slams shut: two hard red squares
                rgb[(np.abs(g.y) > 0.80) & ~g.corner] += c["wrong"] * s["kick"]
        else:  # the prize wheel, quick then slower, a click at a time
            lap = (beat % 16 + f.audio.beat) / 16
            place = np.floor(30 * (1 - (1 - min(1.0, lap / 0.85)) ** 2)) / 12
            if late:  # two wheels, one across the other: gold only where they agree
                one = (s["wheel"] - place) % (1 / 3) < 1 / 10
                two = (s["cross"] + place) % (1 / 3) < 1 / 10
                rgb[one & ~two] += c["pink"] * (0.45 + 0.55 * s["snap"])
                rgb[two & ~one] += c["cyan"] * (0.45 + 0.55 * s["snap"])
                rgb[one & two] += c["quiz"] * (0.6 + 0.4 * s["kick"])
            else:
                wide = 1 / 5 if slam else 1 / 6 if sc.since < 8 else 1 / 12
                for i, tone in enumerate(("pink", "quiz", "cyan")):
                    wedge = (s["wheel"] - place - i / 3) % 1.0 < wide
                    # the jackpot: the first beat pays all three in gold
                    rgb[wedge] += c["quiz"] if slam else c[tone] * (0.55 + 0.45 * s["kick"])
            if lap > 0.85:  # it pays out
                rgb[(np.abs(g.x) < 0.10 + 0.8 * (lap - 0.85) / 0.15) & (g.y > 0.9)] += c["quiz"]
    elif calm:
        # Two searchlights from the rig. They only agree in gold.
        a = 0.55 * np.sin(s["sweep"] * 0.21) + 0.35 * s["aim"]
        b = 0.55 * np.sin(s["sweep"] * 0.17 + 2.0) - 0.35 * s["aim"]
        one = inside(cone(turned(f.cube.xyz, pitch=np.pi - 0.45 * np.cos(s["sweep"] * 0.13), roll=a, at=(-0.9, 1.5, 0)), 0.36))
        two = inside(cone(turned(f.cube.xyz, pitch=np.pi + 0.45 * np.cos(s["sweep"] * 0.11), roll=b, at=(0.9, 1.5, 0)), 0.36))
        both = one * two
        rgb += c["pink"] * ((one - both) * 0.5 * alive)[:, None]
        rgb += c["cyan"] * ((two - both) * 0.5 * alive)[:, None]
        rgb += c["quiz"] * (both * 0.9 * alive)[:, None]
        s["pen"] = (s["pen"] + step / 16) % 1.5
        question(rgb, s, int(s["sweep"] // 24) % 4, c["lamp"], 0.55 * alive, pen=s["pen"])
    elif sc.drops:
        race(rgb, s, c, g, 2 if sc.drops % 3 == 2 else 1)
    else:
        # The thinking clock: twelve ticks round one side, and a second clock once the show is rolling
        tick = beat % 12
        for k in range(1 + (sc.opened >= 32)):
            face = (beat // 24 + 2 * k) % 4
            lit = s["faces"][face]
            gone = np.floor(s["clocks"][face] * 12)
            now = tick if k == 0 else 11 - tick
            rgb[lit & (gone == now)] += c["quiz"] * (0.45 + 0.55 * s["kick"])
            done = (gone < now if k == 0 else gone > now) & (s["clocks"][face] * 12 % 1.0 < 0.5)
            rgb[lit & done] += c["studio"] * 0.8 * alive
        if sc.opened >= 64:  # wrong answers start to come in on the snare
            for corner in ((3, 4), (7, 0), (6, 1), (2, 5))[(beat // 4) % 4]:
                rgb[s["crosses"][corner]] += c["wrong"] * (0.8 * s["snap"])

    rgb *= (1 - 0.3 * h.shine) * sc.light
    # The buzzers, always on top: a podium with a hard lid and a white lamp on it
    for i in range(4):
        level = s["buzz"][i] * alive * sc.hero_light
        if level > 0.03:
            post, lid = s["posts"][i], s["tall"][i] * 2 - 1
            team = c["pink"] if i in (0, 3) else c["cyan"]
            high = g.y[post]
            foot, lamp = post[high < lid], post[np.abs(high - lid - 0.05) < 0.06]
            if level > 0.4:  # a fresh buzz owns its post, an old one only shows where it's dark
                rgb[foot], rgb[lamp] = team * level, c["lamp"] * level
            else:
                rgb[foot] = np.maximum(rgb[foot], team * level)
                rgb[lamp] = np.maximum(rgb[lamp], c["lamp"] * level)
