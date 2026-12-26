"""A grand piano on a rope over a busy pavement. The slab itself is black: you see it by the lamplight it blocks
and by its thin ivory grin of keys, which tilts on the front posts as it swings. A twisted hemp line runs over the
roof, and a lemon street lies along the floor with the piano's hard shadow sliding on it. Every chord pushes
the swing wider, and one more strand of rope pings off each phrase.

The drop lets go: it falls the height of the cube in a beat, bang. From then on the grin lies along the floor as a
real keyboard, chords press its keys, and black-gapped ivory keys shoot up the posts like shrapnel, turn over
at the top and rain down again. After the second fall it bounces and the keys fly in cobalt as well.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Piano Weapon - Instrumental", "artist": "Shadow Child, Doorly", "bpm": 124, "seconds": 296}
SWATCHES = {"ivory": "#fff4d8", "lemon": "#ffd800", "hemp": "#b8641c", "cobalt": "#1440ff"}
KEYS = 40


def setup(cube):
    at = Place(cube)
    tall = at.post | at.corner
    # Which upright a light belongs to: the two at the front first
    upright = np.where(at.z > 0, 0, 2) + (at.x > 0)
    spots = [np.flatnonzero(tall & (upright == k) & (np.abs(at.x) > 0.75) & (np.abs(at.z) > 0.75)) for k in range(4)]
    front = at.z > 0.72
    return {"hero": Hero("stab", 280, 2000), "score": Score(), "at": at, "spots": spots, "front": front,
            "floor": at.y < -0.80, "roof": at.y > 0.80, "tall": np.abs(at.x) > 0.75,
            "key": np.floor((at.x + 1.0) * 7).astype(int).clip(0, 13), "crack": np.abs((at.x + 1.0) * 7 % 1 - 0.5) < 0.36,
            "phase": 0.0, "wide": 0.25, "strands": 0, "ping": 0.0, "fall": -1.0, "down": False, "lands": 0, "bang": 0.0,
            "quiet": 0.0, "loud": 0.0, "busy": False, "press": np.zeros(14), "thud": 0.0, "clap": 0.0, "chord": 0.0, "count": 0,
            "place": np.zeros(KEYS), "speed": np.zeros(KEYS), "where": np.zeros(KEYS, int), "alive": np.zeros(KEYS, bool),
            "blue": np.zeros(KEYS, bool), "slot": 0, "scene": 0, "began": 0}


def throw(st, rng, many, power, blue=False):
    """Send keys up the posts, mostly the two at the front."""
    for j in range(many):
        i = st["slot"] % KEYS
        st["slot"] += 1
        st["where"][i] = (st["slot"] % 2) + (2 if j % 4 == 3 else 0)
        st["place"][i] = -1.0 - 0.10 * (j // 2)
        st["speed"][i] = power * (0.72 + 0.38 * rng.random())
        st["alive"][i] = True
        st["blue"][i] = blue and j % 3 == 0


def render(f, rgb):
    st, c = f.state, f.colour
    h, at = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, rng = s.ear, f.dt / s.span, f.cube.rng
    if f.discontinuity:
        st["alive"][:] = False
        st.update(fall=-1.0, down=False, bang=0.0, quiet=0.0, loud=0.0, strands=0, wide=0.25, busy=False)
    lit = min(1.0, 3 * f.energy)
    st["busy"] = busy = ear.drive > (0.40 if st["busy"] else 0.55)
    st["quiet"] += beats * (not busy)
    st["loud"] = st["loud"] + beats if busy else 0.0
    drop = s.drop or st["quiet"] > 12 and busy and (ear.kick or ear.beat) and s.togo > 4
    if drop or st["loud"] > 6:
        st["quiet"] = 0.0
    for name, hit, slow in (("thud", ear.kick, 0.4), ("clap", ear.snap, 0.35), ("chord", h.note, 0.6), ("ping", False, 0.8), ("bang", False, 1.6)):
        st[name] = 1.0 if hit else st[name] * np.exp(-beats / slow)
    st["press"] *= np.exp(-beats / 0.5)
    if drop and st["fall"] < 0 and not st["down"]:
        st["fall"] = 0.0
        st["lands"] += 1
    elif drop:  # already on the floor: it jumps
        st["bang"] = 1.0
        throw(st, rng, 14, 2.3, True)
    if st["down"] and st["quiet"] > 6:  # a breakdown hauls it up again
        st["down"], st["strands"], st["wide"] = False, 0, 0.2
    if ear.beat:
        st["count"] += 1
        if st["count"] % 32 == 0:
            st["ping"], st["strands"] = 1.0, st["strands"] + 1

    # --- swinging, falling, landed
    if h.note:
        st["wide"] = min(1.0, st["wide"] + 0.16)
    st["wide"] += (0.30 - st["wide"]) * (1 - np.exp(-beats / 10))
    st["phase"] += beats * np.pi / 2  # there and back in four beats
    lean = st["wide"] * np.sin(st["phase"])
    if st["fall"] >= 0:
        st["fall"] += beats
        if st["fall"] >= 0.5:
            st["fall"], st["down"], st["bang"], st["began"] = -1.0, True, 1.0, ear.beats
            throw(st, rng, 14, 2.6, st["lands"] > 1)
    hung = not st["down"]
    haul = np.clip(1 - st["quiet"] / 24, 0, 1) if not busy else 0.0
    height = 0.25 - 0.75 * haul
    if st["fall"] >= 0:
        height -= 1.3 * (st["fall"] / 0.5) ** 2
    x, y, front, floor, roof = at.x, at.y, st["front"], st["floor"], st["roof"]

    if hung:
        # Lamplight behind, only between the slab and the street, and the slab cuts it off hard
        line = height + 0.55 * lean * x
        body = (y > line) & (y < line + 0.85 + 0.25 * np.cos(2 * x + 0.6))
        lamp = 0.20 + (0.30 * st["thud"] if busy else 0.10 * st["chord"])
        post = st["tall"] & front & ~roof & ~floor
        rgb += c["hemp"] * (post * ~body * lamp * lit)[:, None]
        # The grin
        grin = front & st["tall"] & (np.abs(y - line) < 0.17)
        teeth = np.floor((y - line + 0.17) / 0.085).astype(int) % 2 == 0
        rgb += c["ivory"] * (grin * np.where(teeth, 1.0, 0.12) * (0.45 + 0.65 * max(st["chord"], h.level * 0.6)) * lit * s.hero_light)[:, None]
        # Rope over the roof, twisted. It gets thinner as strands go.
        twist = (x * 5 + y * 2 + at.z * 2 + 0.6 * lean) % 1.0
        left = max(0.22, 0.62 - 0.10 * (st["strands"] % 5))
        rope = roof & (at.z > (-1.1 if busy else 0.2)) & (twist < left)
        rgb += c["hemp"] * (rope * (0.55 + 0.45 * st["clap"] * busy) * lit)[:, None]
        if st["ping"] > 0.03:
            away = roof & front & (np.abs(np.abs(x) - 1.1 * (1 - st["ping"])) < 0.10)
            rgb += c["ivory"] * (away * st["ping"] * lit)[:, None]
        # The street, and the shadow sliding over it
        reach = 0.42 + 0.12 * st["thud"]
        shade = np.abs(x + 1.1 * lean) < reach
        street = floor & (at.z > (-1.1 if busy else 0.6)) & ~shade
        rgb += c["lemon"] * (street * (0.38 + (0.55 * st["thud"] if busy else 0.12 * st["chord"])) * lit)[:, None]
        if busy:  # chords rattle loose keys out of it even before it falls
            if h.note:
                throw(st, rng, 2, 1.9)
    else:
        # --- on the floor, a keyboard
        scene = (ear.beats - st["began"]) // 32 % 4
        if h.note or ear.beat and h.level > 0.5:
            low = int(np.clip(h.pitch, 0, 1) * 9 + rng.integers(0, 3))
            st["press"][[low % 14, (low + 2) % 14, (low + 4) % 14]] = 1.0
            throw(st, rng, 3 if scene != 1 else 2, 2.35, st["lands"] > 1 or scene == 3)
        if ear.kick:
            throw(st, rng, 2, 1.75, scene == 3)
        press = st["press"][st["key"]]
        board = floor & front & st["crack"]
        rgb += c["ivory"] * (board * (0.26 + 0.80 * press) * lit)[:, None]
        rgb += c["lemon"] * (floor & ~front & (at.z > -0.2 - 0.8 * st["bang"])).astype(np.float32)[:, None] * ((0.24 + 0.70 * st["thud"]) * lit)
        # The roof answers: the same keys, lemon, from the other end, and the clap slams its lid
        if scene in (1, 3):
            lid = roof & front & st["crack"]
            rgb += c["lemon"] * (lid * (0.12 + 0.9 * st["press"][13 - st["key"]]) * lit)[:, None]
        else:
            shut = np.abs(x) > 1 - 0.95 * st["clap"]
            rgb += c["lemon"] * (roof * front * shut * 0.8 * st["clap"] ** 0.5 * lit)[:, None]
            # Stage light down the sides of the roof, stepping to the back with the beat
            step = np.floor((1 - at.z) * 2).astype(int) % 4 == ear.beats % 4
            rgb += c["hemp"] * (roof * ~front * np.where(step, 0.8, 0.2) * lit)[:, None]
        # Bang: lemon dust goes out along the floor and up
        if st["bang"] > 0.04:
            dust = (y + 1 < 1.6 * (1 - st["bang"])) & (y + 1 > 1.6 * (1 - st["bang"]) - 0.35)
            rgb += c["lemon"] * (dust * st["bang"] * lit)[:, None]

    # --- flying keys: up fast, over, and down in time
    fly = st["alive"]
    if fly.any():
        st["speed"] -= 1.25 * beats
        st["place"] += st["speed"] * beats
        st["alive"] = fly = fly & ~((st["place"] < -1.15) & (st["speed"] < 0))
        for k, spot in enumerate(st["spots"]):
            mine = np.flatnonzero(fly & (st["where"] == k))
            if not len(mine):
                continue
            gap = np.abs(y[spot][:, None] - np.minimum(st["place"][mine], 2.12 - st["place"][mine]))
            size = 0.085 + 0.045 * (st["blue"][mine])
            on = np.where(gap < size, 1.0, 0.0)
            blue = st["blue"][mine]
            bright = (0.95 if k < 2 else 0.6) * lit * s.hero_light
            rgb[spot] = rgb[spot] * (1 - 0.8 * on.max(axis=1))[:, None]
            if (~blue).any():
                rgb[spot] += c["ivory"] * (on[:, ~blue].max(axis=1) * bright)[:, None]
            if blue.any():
                rgb[spot] += c["cobalt"] * (on[:, blue].max(axis=1) * bright)[:, None]
    rgb *= max(s.light, 0.12 * s.hero_light)
