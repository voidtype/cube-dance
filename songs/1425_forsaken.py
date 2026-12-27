"""A board game left behind in an empty house. One ivory pawn stands on a bottom edge. Its long grey
shadow creeps over the floor and up the far wall as the days go by, long grey streaks of dust light sink
down the posts, and each sung syllable lights one amber window upstairs, the memory of whoever used to play.
At the drop a doorway of white slams on, the front post, the right post and the beam between them, and two
solid cream dice crash through the frame, knocking edge to edge on the beat. The doorway comes back at every
new throw, and the pawn finally moves: one square a beat, 56 squares round floor, wall and ceiling and back to its corner,
where home lights up around it. In the second drop the doorway opens on the other side, the whole board burns orange from the first beat,
and a lost red pawn walks the other way to meet it.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, ball, box, inside, turned

API = 1
CROWD_TURN = 2  # its best side faces the crowd
SONG = {"title": "Forsaken", "artist": "Alix Perez ft. Peven Everett & SpectraSoul, Alix Perez, Peven Everett, SpectraSoul",
        "bpm": 171.96, "seconds": 360}
SWATCHES = {"ivory": "#ffe9c4", "walnut": "#7a3310", "shadow": "#5b6b8c", "amber": "#ff9a2e", "ox": "#e01822",
            "cream": "#ffd9a0", "ember": "#ff5a08"}
WAY = (5, 1, 0, 4, 6, 2, 3, 7, 5)  # round the floor, up a wall, round the ceiling, down home
SIDE = 7  # squares to an edge, the corner piece being the first
LAP = 56
# Where each die knocks, beat by beat: it comes in high and ends up lying on the floor
THROWS = (((-1.2, 2.6, 0.2), (0.1, 1.15, 1.15), (1.15, -0.1, 1.15), (0.5, -1.15, 1.15), (-0.45, -1.15, 1.15)),
          ((1.4, 2.6, -1.2), (1.15, 0.9, -1.15), (0.0, 1.15, -1.15), (-1.15, 0.0, -1.15), (-1.15, -1.15, -0.4)))


def visit(f):
    """Which chorus of the song this is, if the deck knows: a jump into the last one still gets the last one's look."""
    song, count, was = f.track, 0, False
    if song and song.elapsed is not None:
        for part in song.phrases:
            if part.time > song.elapsed + 0.2:
                break
            count, was = count + (part.kind == "chorus" and not was), part.kind == "chorus"
    return count


def setup(cube):
    square = np.full(cube.n, -1)
    for leg, (a, b) in enumerate(zip(WAY[:-1], WAY[1:])):
        lights, far = cube.route(a, b)
        along = cube.edges[lights]
        square[lights[along]] = leg * SIDE + 1 + np.clip(((far[along] - 0.14) / 0.72 * 6).astype(int), 0, 5)
        square[cube.corner[a]] = leg * SIDE
    at = Place(cube)
    centre = np.stack([cube.xyz[square == q].mean(axis=0) for q in range(LAP)])
    xyz = cube.xyz.astype(np.float32)
    # two doorways, each two posts and the beam over them: near and right, then near and left
    high = at.y > 0.72
    posts = [(at.x * sx > 0.7) & (at.z * sz > 0.7) for sx, sz in ((1, 1), (1, -1), (-1, 1))]
    doors = [np.flatnonzero(posts[0] | posts[1] | high & (at.x > 0.7)), np.flatnonzero(posts[0] | posts[2] | high & (at.z > 0.7))]
    return {"doors": doors, "dusty": at.post & (at.lane > 0.62), "hero": Hero("voice", 260, 1200), "score": Score(), "at": at, "xyz": xyz, "square": square,
            "centre": centre, "home": at.gaps[:, 5], "spare": np.flatnonzero(square < 0),
            "creaks": np.where(square < 0, at.edge * 6 + np.clip(((np.abs(xyz).min(axis=1) * np.sign(
                xyz[np.arange(cube.n), np.abs(xyz).argmin(axis=1)]) + 1) * 3).astype(int), 0, 5), -1),
            "creak": 0, "knock": 0.0, "window": np.zeros(LAP), "last": 38, "days": 0.0, "beat": 0.0,
            "step": 0, "pawn": 3, "go": 9.0, "throw": 99.0, "turn": 0, "stride": 0.0}


def add(rgb, tone, much):
    """Add a colour, touching only the lights that get any."""
    on = np.flatnonzero(much)
    rgb[on] += tone * much[on, None]


def close(xyz, p, reach=1.0):
    """The lights a small solid could possibly touch."""
    return np.flatnonzero((np.abs(xyz - np.asarray(p, np.float32)) < reach).all(axis=1))


def pips(p, r):
    """Dark dots on the faces of a die, as metres to the nearest."""
    q = np.sort(np.abs(p), axis=1)
    return np.minimum(np.hypot(q[:, 0], q[:, 1]), np.hypot(q[:, 0] - r * 0.52, q[:, 1] - r * 0.52)) - r * 0.2


def pawn(xyz, at, size):
    """A wide foot, a thin neck and a round head, standing on whichever edge it's on."""
    p = xyz - at
    side = np.maximum(np.abs(p[:, 0]), np.abs(p[:, 2]))
    foot = np.maximum(side - 0.36 * size, np.abs(p[:, 1] + 0.16) - 0.08)
    neck = np.maximum(side - 0.13 * size, np.abs(p[:, 1]) - 0.24)
    head = ball(p - np.array([0, 0.24 * size, 0], np.float32), 0.22 * size)
    return np.minimum(np.minimum(foot, neck), head)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, xyz, square = st["hero"], st["at"], st["xyz"], st["square"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["window"][:] = 0
        st.update(throw=99.0, go=9.0, knock=0.0, stride=0.0)
    alive = min(1.0, 4 * f.energy)
    playing = s.drops > 0 and s.storm > 0.4 or s.storm > 0.85
    second = s.drops >= 2 or visit(f) >= 2
    st["days"] += beats / 64
    st["go"] += beats
    st["throw"] += beats
    st["knock"] *= np.exp(-beats / 0.45)

    # --- the game: a square a beat, eight beats' rest at home
    if s.drop:
        st["step"], st["throw"], st["turn"] = 0, 0.0, 0
    if ear.beat and playing:
        if not s.drop:
            st["step"] = (st["step"] + 1) % 64
        st["go"] = 0.0
        if st["step"] % (8 if s.scene % 2 == 0 else 16) == 0 and not s.drop:
            st["throw"], st["turn"] = 0.0, st["turn"] + 1
    step = st["step"] if s.drops or playing else 0
    now, hop = min(step, LAP) % LAP, min(1.0, st["go"] / 0.4)
    hop = hop * hop * (3 - 2 * hop)
    here = st["centre"][now] if s.drops or playing else st["centre"][3]
    if 0 < step <= LAP:
        here = st["centre"][(step - 1) % LAP] * (1 - hop) + here * hop
    st["stride"] += (playing - st["stride"]) * (1 - np.exp(-beats / 1.0))

    # --- the shadow: a day is sixteen bars, long at both ends of it and short at noon
    day = st["days"] % 1
    sun = np.arctan2(-here[2], -here[0]) + 1.15 * np.cos(np.pi * day * 1.0)
    dx, dz = xyz[:, 0] - here[0], xyz[:, 2] - here[2]
    ahead = dx * np.cos(sun) + dz * np.sin(sun)
    aside = np.abs(dz * np.cos(sun) - dx * np.sin(sun))
    tall = -0.9 + 1.7 * abs(np.cos(np.pi * day)) ** 1.5
    if here[1] < 0:
        dark = (ahead > 0.3) * inside(aside - 0.14 - 0.14 * ahead, 0.02) * (xyz[:, 1] < tall)
        add(rgb, c["shadow"], dark * (1.0 - 0.45 * st["stride"]) * alive)

    # --- dust in the light: a streak a third of a post long on a few strips, sinking
    fall = (g.up * 0.75 + g.lane * 3 + st["days"] * 2.2) % 1
    add(rgb, c["shadow"], (fall < 0.27) * st["dusty"] * (0.9 - 0.6 * st["stride"]) * alive)

    # --- a floorboard creaks on each kick, on the edges that aren't part of the game
    if ear.kick:
        st["creak"], st["knock"] = (st["creak"] + 5) % 12, 1.0
    spots = [q for q in np.unique(st["creaks"]) if q >= 0] if "spots" not in st else st["spots"]
    st["spots"] = spots
    board = st["creaks"] == spots[(st["creak"] * 7) % len(spots)]
    add(rgb, c["walnut"], board * st["knock"] * 1.1 * alive)

    # --- the squares already walked, light and dark by turns
    if playing or s.drops and s.storm > 0.15:
        behind = (step - square) if step <= LAP else np.full(len(square), 99)
        tail = (square >= 0) * (behind > 0) * (behind < 15) * (1 - behind / 18.0) * s.storm
        light = square % 2 == 0
        add(rgb, c["cream"], tail * light * 0.8)
        add(rgb, c["walnut"], tail * ~light * 1.2)
        if second:  # the board burns from the first beat, a third of it at a time, stepping round on the beat
            add(rgb, c["ember"], (square >= 0) * ((square + ear.beats) % 3 == 0) * (0.6 + 0.4 * ear.thump) * s.storm)
        elif s.scene % 2:  # every other scene the whole board shows itself, and swaps over each bar
            add(rgb, c["walnut"], (square >= 0) * ((square + ear.beats // 4) % 2 == 0) * (0.45 + 0.35 * ear.thump) * s.storm)
        # the snare shows the next move
        nxt = (square > step) & (square <= step + 2)
        add(rgb, c["ivory"], nxt * ear.crack * 0.5 * s.storm)
        if step >= LAP:  # home: the light goes out from the corner, a notch a beat
            reach = (step - LAP + hop) / 7.0
            ring = (st["home"] < reach) & (st["home"] > reach - 0.3)
            add(rgb, c["amber"], ring * 0.9 + (st["home"] < 0.2) * 0.8)

    # --- the doorway: all of it on the hit, then it drains down into the floor
    if st["throw"] < 5 and playing:
        t, big = st["throw"], s.since < 6
        level = 1.0 - max(0.0, t - (2.0 if big else 0.5)) / (3.0 if big else 1.0)
        if level > 0:
            door = st["doors"][1 if second else 0]
            door = door[g.up[door] < level * 1.02]
            rgb[door] = np.maximum(rgb[door], c["ivory"] * ((1.0 if big else 0.7) * alive))

    # --- the dice
    if st["throw"] < 7.5:
        t, flip = st["throw"], -1 if (st["turn"] + second) % 2 else 1
        for k, places in enumerate(THROWS):
            at = np.array(places) * (flip, 1, 1 if k else flip)
            j = min(int(t), 3)
            u = min(1.0, t - j) if t < 4 else 1.0
            p = at[j] * (1 - u) + at[j + 1] * u
            p[1] += 0.5 * u * (1 - u) * (j > 0)
            roll = (j + u) * np.pi / 2 * (1.0 if j < 3 else 1.0)
            near = close(xyz, p)
            q = turned(xyz[near], 0.5 * roll + k, roll, 0.3 * (1 - min(1, t / 4)), at=p)
            r = 0.56
            shell = box(q, r, r, r)
            die = np.zeros(len(shell), np.float32)
            hit = np.flatnonzero(shell < 0.02)
            die[hit] = inside(np.maximum(shell[hit], -pips(q[hit], r)), 0.012)
            bright = (0.75 + 0.45 * np.exp(-(t % 1) * 4) * (t < 4)) * np.clip((7.5 - t) / 2.5, 0, 1)
            rgb[near] *= (1 - 0.9 * np.clip(-shell * 30, 0, 1) * min(1.0, bright * 2))[:, None]
            rgb[near] += c["cream"] * (die * bright)[:, None]
    rgb *= s.light

    # --- the voice: a window upstairs for each syllable, and the pawn lifts its head to it
    st["window"] *= np.exp(-beats / (1.1 + 1.6 * h.level))
    if h.note:
        q = 28 + int(np.clip(h.pitch, 0, 0.999) * 10) * 2
        st["last"] = q if q != st["last"] else 28 + (q - 28 + 6) % 21
        st["window"][:] *= 0.45
        st["window"][st["last"]:st["last"] + 3] = 1.0
    glow = np.where(square >= 0, st["window"][square], 0)
    add(rgb, c["amber"], glow * (0.75 + 0.5 * h.level) * s.hero_light * alive)

    rise = np.sin(np.pi * hop) * 0.12 * playing
    lift = here + np.array([0, rise, 0])
    near = close(xyz, lift)
    body = inside(pawn(xyz[near], lift.astype(np.float32), 1.5 - 0.25 * st["stride"] + 0.3 * h.level), 0.015)
    rgb[near] *= (1 - 0.85 * body)[:, None]
    rgb[near] += c["ivory"] * (body * (0.9 + 0.3 * max(h.level * h.shine, 1 - hop)) * max(s.hero_light, 0.12) * alive)[:, None]
    if second and playing:
        back = st["centre"][(LAP - now) % LAP]
        old = st["centre"][(LAP - max(now - 1, 0)) % LAP]
        spot = old * (1 - hop) + back * hop + (0, rise, 0)
        near = close(xyz, spot)
        lost = inside(pawn(xyz[near], spot.astype(np.float32), 1.15), 0.015)
        rgb[near] *= (1 - 0.85 * lost)[:, None]
        rgb[near] += c["ox"] * (lost * 1.2 * s.hero_light)[:, None]
