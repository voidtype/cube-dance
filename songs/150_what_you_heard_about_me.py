"""Chinese whispers. The eight corners are people and the edges are how they talk.

One idea, the RUMOUR: a word made of six cells, some lit and some blank, that you see as hard dashes.
Four things happen to it:
  whisper  In the intro one ice-blue word creeps along one edge at a time through the dark. Each corner
           that hears it changes a cell and sours the colour (ice, acid, coral, magenta), then passes it
           on. Every sixteen beats someone else starts telling it too.
  shout    The drop is a chain reaction. The first corner yells the word as rings of light, and every
           corner yells its own version the moment those rings reach it. Each sung syllable is a yell.
  gossip   Then every eight bars: six words race along the edges, or fingers point through the cube at
           the one it's all about (the "me", white), or two far corners argue and turn white where they clash.
  twist    In the breakdown the truth is a flat white sheet, and every syllable wrings it a bit further.
The drop after the long hush is the mob: all eight corners at once, one half shouting over the other.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, cone, inside, skin, turned

API = 1
SONG = {"title": "What You Heard About Me (Clean) 2A 175", "artist": "Posk, Ekstatic", "bpm": 175, "seconds": 159}
SWATCHES = {"ice": "#8fdcff", "acid": "#c8ff00", "coral": "#ff4a1c", "magenta": "#ff0a8c", "white": "#fff4ea"}
CELLS = 6
TRUTH = np.array([1, 1, 0, 1, 0, 0], np.float32)


def retell(word, rng):
    """The same word with one cell wrong. Never empty, never solid."""
    new = word.copy()
    while True:
        i = rng.integers(CELLS)
        new[i] = 1 - new[i]
        if 2 <= new.sum() <= 4:
            return new


def teller(rng, at=0):
    return {"at": at, "to": at ^ int((4, 2, 1)[rng.integers(3)]), "gone": 0.0, "word": TRUTH.copy(), "gen": 0}


def setup(cube):
    at = Place(cube)
    s = {"hero": Hero("voice", 280, 1300), "score": Score(), "at": at, "rng": np.random.default_rng(150),
         "gaps": at.gaps.T.astype(np.float32), "xyz": cube.xyz.astype(np.float32),
         "parity": np.array([bin(i).count("1") % 2 for i in range(8)]),
         "far": np.linalg.norm(cube.corner_xyz[:, None] - cube.corner_xyz[None], axis=2) / 2.6}
    # A finger from each corner to each other one: how far along it, and how far outside it
    aim = {}
    for a in range(8):
        for b in range(8):
            if bin(a ^ b).count("1") >= 2:
                d = (cube.corner_xyz[b] - cube.corner_xyz[a]) / np.linalg.norm(cube.corner_xyz[b] - cube.corner_xyz[a])
                yaw = np.arctan2(d[0], d[2])
                p = turned(cube.xyz - cube.corner_xyz[a], yaw=yaw, pitch=np.arccos(d[1]))
                if p[at.gaps[:, b].argmin(), 1] < 1:  # turned the other way round
                    p = turned(cube.xyz - cube.corner_xyz[a], yaw=yaw, pitch=-np.arccos(d[1]))
                aim[a, b] = inside(cone(p, 0.27)) , (p[:, 1] / 2.6).astype(np.float32)
    s["aim"] = aim
    clear(s)
    return s


def clear(s):
    s.update(tellers=[teller(s["rng"])], yells=[], points=[], said=np.zeros(8), gen=np.zeros(8), clock=0.0,
             words=[TRUTH.copy() for _ in range(8)], turn=0, twist=0.0, spin=0.0, quiet=9.0, me=7, mob=0.0, calm=0.0, away=99.0, act=0, riot=False)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, rng = st["hero"], st["at"], st["rng"]
    s = st["score"].follow(f, h)
    if f.discontinuity:
        clear(st)
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 4 * f.energy)
    shades = np.stack((c["ice"], c["acid"], c["coral"], c["magenta"]))

    def shade(gen):
        """The further from the truth, the more poisonous. Once magenta, it stays a lie."""
        v = min(float(gen) / 2.5, 3.0)
        i = min(int(v), 2)
        return shades[i] + (shades[i + 1] - shades[i]) * (v - i)

    def spell(word, behind, cell):
        """Light the cells of a word that trails ``behind`` its front."""
        k = np.floor(behind / cell)
        ok = (k >= 0) & (k < CELLS)
        return np.where(ok, word[np.clip(k, 0, CELLS - 1).astype(int)], 0)

    def yell(who, delay=0.0, reach=1.9, cell=0.075, tone=None, speed=0.8):
        st["words"][who] = retell(st["words"][who], rng)
        st["gen"][who] += 1
        tone = shade(2.5 + st["gen"][who] % 6) if tone is None else tone
        st["yells"] = st["yells"][-19:] + [[-delay, who, st["words"][who], tone, reach, cell, speed]]

    st["clock"] += beats * alive
    st["quiet"] += beats
    st["said"] *= np.exp(-beats / 0.7)
    act = st["act"]
    chorus = float(np.clip((s.storm - 0.55) / 0.25, 0, 1))
    # After the first drop, whenever the shouting stops
    wrung = (1 - chorus) * (act > 0 and not st["riot"])
    st["calm"] += (wrung - st["calm"]) * (1 - np.exp(-beats / 1.5))
    calm = st["calm"]
    # Only shouting after a real hush is a new act. A drop inside a chorus is the same row going on
    if s.drop and st["away"] > 16:
        st["riot"] = st["act"] > 0 and st["away"] > 40  # a long hush, so everyone has heard it by now
        st["act"] += 1
    st["away"] = 0.0 if chorus > 0.3 else st["away"] + beats
    act = st["act"]
    mode = "whisper"
    if chorus > 0.3:
        order = (("mob", "argue", "point", "race") if st["riot"] else
                 (("shout", "race", "point", "argue"), ("point", "race", "shout"), ("argue", "race", "point"))[max(act - 1, 0) % 3])
        mode = order[int(s.scene) % len(order)]

    # --- the drop: a yell, and everyone it reaches yells their own version -------------------
    if s.drop:
        st["yells"], st["points"] = [], []
        if not st["riot"]:  # one voice, then everyone it reaches
            first = (0, 6, 3)[max(st["act"] - 1, 0) % 3]
            yell(first, delay=-0.25, reach=1.9, cell=0.17, tone=c["acid"], speed=1.3)
            for who in (w for w in range(8) if w != first):
                away = st["far"][first, who]
                yell(who, delay=away / 1.3 - 0.25, reach=0.85, cell=0.10, tone=shade(3 + 3.2 * away), speed=0.9)
        else:  # nobody waits their turn: half the room, then the other half, and again
            for n in range(4):
                for who in np.flatnonzero(st["parity"] == n % 2):
                    yell(who, delay=n - 0.2, reach=0.62, cell=0.12, tone=c["coral" if n % 2 else "magenta"], speed=1.1)
    settled = s.since > (4 if st["riot"] else 2.6)

    # --- shouting ------------------------------------------------------------------------------
    say = (h.note or ear.beat) and st["quiet"] > (0.9 if h.note else 1.9)
    if mode in ("shout", "argue") and settled and say:
        st["quiet"], st["turn"] = 0.0, st["turn"] + 1
        if mode == "shout":
            yell((0, 7, 2, 5, 1, 6, 3, 4)[st["turn"] % 8], cell=0.06 + 0.05 * h.pitch)
        else:
            pair = int(s.scene) % 4
            side = st["turn"] % 2
            yell(pair ^ (7 * side), reach=1.5, cell=0.085, tone=c["magenta"] if side else c["acid"])
    left = np.zeros(g.n, np.float32)
    both = np.zeros(g.n, np.float32)
    for one in st["yells"]:
        one[0] += beats
        age, who, word, tone, reach, cell, speed = one
        if age < 0:
            continue
        gap = st["gaps"][who]
        if age < 0.35:
            st["said"][who] = 1.0
        light = spell(word, speed * (age + 0.15) - gap, cell) * (gap < reach) * np.clip(1.8 - speed * age / reach, 0, 1)
        both = np.maximum(both, np.minimum(left, light))
        left = np.maximum(left, light)
        rgb += (light * (0.75 + 0.35 * h.level) * chorus)[:, None] * tone
    st["yells"] = [y for y in st["yells"] if y[6] * y[0] < y[4] + CELLS * y[5]]
    if mode == "argue":  # nobody can be heard where they clash
        rgb += c["white"] * (both * chorus)[:, None]

    # --- whispering, and racing gossip ---------------------------------------------------------
    racing = mode == "race"
    many = 6 if racing else 1 if calm > 0.5 or alive < 0.2 or act and s.drive < 0.5 else 6 if act else min(4, 1 + int(st["clock"] // 16))
    if len(st["tellers"]) < many:
        new = teller(rng, st["tellers"][0]["at"] if not racing else int(rng.integers(8)))
        new.update(word=retell(st["tellers"][0]["word"], rng), gen=st["tellers"][0]["gen"] + 1)
        st["tellers"].append(new)
    elif len(st["tellers"]) > many:
        st["tellers"].pop()
    pace = 1.0 if racing else 0.25 if calm > 0.5 else 0.5
    show = alive * (chorus if racing else 1 - chorus)
    for one in st["tellers"]:
        one["gone"] += beats * pace * min(1.0, 3 * alive)
        if one["gone"] >= 1.0:
            was, one["at"], one["gone"] = one["at"], one["to"], 0.0
            st["said"][one["at"]] = 1.0
            turns = [d for d in (4, 2, 1) if one["at"] ^ d != was]
            one["to"] = one["at"] ^ turns[int(rng.integers(2))]
            one["last"] = (was, one["word"], one["gen"])
            one["word"], one["gen"] = retell(one["word"], rng), one["gen"] + (1 if racing else 0.35)
            one["gen"] = 3 if racing and one["gen"] > 9 else min(one["gen"], 9)
            st["gen"][one["at"]] = one["gen"]
        if show < 0.01:
            continue
        cell = 0.11 if racing else 0.075
        idx, along = f.cube.route(one["at"], one["to"])
        rgb[idx] += (spell(one["word"], one["gone"] - along, cell) * show * (0.6 + 0.6 * h.level))[:, None] * shade(one["gen"])
        if "last" in one:  # the tail of the last version is still leaving the edge before
            was, word, gen = one["last"]
            idx, along = f.cube.route(was, one["at"])
            rgb[idx] += (spell(word, 1 + one["gone"] - along, cell) * show * 0.8)[:, None] * shade(gen)

    # --- fingers pointing at the one it's about --------------------------------------------------
    if mode == "point" and settled:
        if ear.beat:
            st["turn"] += 1
            if st["turn"] % 8 == 0:
                st["me"] = int(st["me"] ^ (4, 2, 1)[rng.integers(3)])
        if ear.beat and st["turn"] % 2 == 0 or h.note and st["quiet"] > 1:
            st["quiet"] = 0.0
            who = [a for a in range(8) if (a, st["me"]) in st["aim"]]
            a = who[int(rng.integers(len(who)))]
            st["words"][a] = retell(st["words"][a], rng)
            st["said"][a] = 1.0
            st["points"] = st["points"][-2:] + [[0.0, a, st["me"], st["words"][a], 3 + 5 * rng.random()]]
        rgb += c["white"] * (inside(st["gaps"][st["me"]] - 0.17 - 0.16 * h.level) * chorus)[:, None]
    for one in st["points"]:
        one[0] += beats
        age, a, b, word, gen = one
        finger, along = st["aim"][a, b]
        run = word[((along * 6 - 3 * age) % CELLS).astype(int)]
        light = finger * (along < 1.6 * age) * (0.18 + 0.82 * run) * np.clip(2.2 - 0.75 * age, 0, 1)
        rgb += (light * chorus)[:, None] * shade(gen)
    st["points"] = [p for p in st["points"] if p[0] < 3 and mode == "point"]

    # --- the mob: every corner at once, half of them over the other half --------------------------
    if mode == "mob" and settled:
        half = ear.beats // 2 % 2
        st["mob"] += beats * (1.6 + 2 * h.level)
        for who in range(8):
            loud = st["parity"][who] == half
            if ear.beat and loud and ear.beats % 2 == 0:
                st["words"][who], st["said"][who] = retell(st["words"][who], rng), 1.0
            gap = st["gaps"][who]
            reach = 0.26 + 0.34 * max(h.level, ear.thump) if loud else 0.14
            word = st["words"][who][((st["mob"] - gap * 11) % CELLS).astype(int)]
            rgb += (word * (gap < reach) * (1.0 if loud else 0.35) * chorus)[:, None] * shade(8 if half else 3)

    # --- the breakdown: the truth, wrung a little further by every syllable ------------------------
    if calm > 0.01:
        if h.note:
            st["twist"] = min(st["twist"] + 0.09, 3.0)
        st["spin"] += beats * 0.07
        turn = st["spin"] + st["twist"] * g.x
        sheet = skin(g.y * np.cos(turn) - g.z * np.sin(turn), 0.14)
        lie = min(1.0, st["twist"] / 3)
        rgb += (sheet * calm * alive * (0.55 + 0.6 * h.level))[:, None] * (c["white"] + (c["magenta"] - c["white"]) * lie * np.abs(g.x)[:, None])
    elif chorus > 0.5:
        st["twist"] = 0.0

    # --- the people: a corner lights as it speaks, and an ember stays with whoever has heard it ------
    for who in range(8):
        mouth = st["said"][who]
        heard = 0.09 * (st["gen"][who] > 0) * (1 - chorus) * alive
        if who == 0 and act == 0:
            heard = max(heard, 0.05 + 0.05 * np.sin(0.8 * f.t) ** 2)
        if mouth > 0.03 or heard > 0:
            rgb += (inside(st["gaps"][who] - 0.10 - 0.07 * mouth) * max(heard, mouth * alive))[:, None] * shade(st["gen"][who])
    rgb *= max(s.light, s.hero_light * 0.6 * calm)
