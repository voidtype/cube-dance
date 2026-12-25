"""A clockwork jack-in-the-box. Four ideas:
CRANK - a brass handle ratchets round one side of the cube, a notch for each hat. The intro is only that.
LID - a tilting sheet, hinged at the back, that rattles harder and harder and leaks light at its lip.
SPRING - a thick turquoise coil on the post he stands on and the one across from it, with real weight: the kick squashes it, the bass throws it.
JACK - the hero, a big two-colour harlequin head on the spring, hopping to a new corner on bass notes and snares, his two colours swapping on some landings.
The breakdown lets the head off its spring, to drift like a balloon while the crank slowly winds back. If it
goes on, an ivory lid presses down from above and squeezes him back into the red box.
First drop: Jack bursts out as big as half the cube and shrinks notch by notch. Later he's stuffed back and pops
again, the box is kicked onto its side and its head, and he starts to juggle: three balls that drop down a post,
bounce, and are thrown along to the next. Second drop: two giants from two boxes face to face, hopping
opposite ways round, turquoise where they overlap, and a crack of ivory each time they butt heads.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Breach - Jack (Hoax Rework)", "artist": "", "bpm": 174, "seconds": 218}
SWATCHES = {"tin": "#D00818", "spring": "#00B8B0", "brass": "#FF9808", "motley": "#FF1070", "ivory": "#FFE8B0"}

# The posts in the order Jack hops round them, as (v, w)
RIM = np.array([(1, -1), (1, 1), (-1, 1), (-1, -1)], np.float32)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    views = []
    # out of the box, away from the hinge, sideways: standing, on its side, on its head, on the other side
    for u, v, w in ((p[:, 1], p[:, 2], p[:, 0]), (p[:, 0], p[:, 2], p[:, 1]),
                    (-p[:, 1], p[:, 2], p[:, 0]), (-p[:, 0], p[:, 2], p[:, 1])):
        views.append((u, v, w, np.arctan2(w, v) / (2 * np.pi) % 1.0))
    # Distance round the crank's face, 0-1, evenly along its four edges
    y, z = p[:, 1], p[:, 2]
    big = np.maximum(np.maximum(np.abs(y), np.abs(z)), 1e-3)
    y, z = y / big, z / big
    lap = np.where(y > 0.999, 1 + z, np.where(z > 0.999, 3 - y, np.where(y < -0.999, 5 - z, 7 + y))) / 8 % 1.0
    return {"hero": Hero("bass", 55, 260), "score": Score(), "views": views, "lap": lap,
            "face": p[:, 0] > 0.88, "crank": 0.0, "goal": 0.0, "jolt": 0.0, "air": 0.0, "drift": 0.0,
            "h": np.zeros(2), "v": np.zeros(2), "post": 0.0, "to": 0, "lid": 0.0, "bell": 0.0, "hop": 0.0, "wait": 9.0,
            "coat": 0, "worn": 9.0, "pop": 9.0, "stuffed": False, "clash": 9.0, "met": False}


def head(view, h, post, size):
    """Jack: a block of motley, cut into diamonds by two hard diagonals."""
    u, v, w, _ = view
    k = int(np.floor(post)) % 4
    c = RIM[k] + (RIM[(k + 1) % 4] - RIM[k]) * (post % 1)
    du, dv, dw = u - (2 * h - 1), v - c[0], w - c[1]
    # An octahedron, so its tips run out along the edges like a jester's hat
    body = np.abs(du) + np.abs(dv) + np.abs(dw) < size
    return body, (du + dv * c[0] + dw * c[1]) * 1.9 % 1.0 < 0.5


def juggled(view, beat):
    """A ball that drops down a post and bounces for a beat, then is thrown along the rim for a beat."""
    k, part = int(beat // 2), beat % 2
    along = max(0.0, part - 1.0)
    c = RIM[-k % 4] + (RIM[(-k - 1) % 4] - RIM[-k % 4]) * along
    fall = 1.5 * (1 - (2 * part - 1) ** 2) if part < 1 else 0.0
    return np.abs(view[0] - 0.95 + fall) + np.abs(view[1] - c[0]) + np.abs(view[2] - c[1]) < 0.42


def render(f, rgb):
    st, col = f.state, f.colour
    hero = st["hero"]
    s = st["score"].follow(f, hero)
    ear, beats = s.ear, min(f.dt / s.span, 0.25)
    if f.discontinuity:
        st["h"][:] = st["v"][:] = 0.0
        st["jolt"] = 0.0
        st["pop"] = st["clash"] = st["worn"] = 9.0
    out = s.storm > 0.5
    floating = not out and s.calm > 3 and s.opened > 8
    two = out and s.drops > 1 and s.scene % 3 != 1
    act = s.scene % 4 if out else 0
    first = 0 if not out else (0, 0, 1, 2)[act]
    if two:
        first = 1 if s.scene % 2 == 0 else 0
    # -- The clockwork. Hats turn the crank a notch; left alone it runs down slowly
    rise = ear.air > 0.45 and st["air"] <= 0.45
    st["air"] = ear.air
    st["wait"] += beats
    if (rise or ear.beat) and st["wait"] > 0.2:
        st["goal"] += 1 / 16
        st["wait"] = 0.0
    st["goal"] += beats / (32 if floating else 96)
    st["crank"] += (st["goal"] - st["crank"]) * (1 - np.exp(-beats / 0.07))
    st["jolt"] *= np.exp(-beats / 0.3)
    wound = min(1.0, s.opened / 80) if not s.drops else 0.8
    if ear.snap or ear.kick and s.opened > 32:
        st["jolt"] = 1.0
    st["bell"] = 1.0 if ear.snap else st["bell"] * np.exp(-beats / 0.45)
    # -- The spring: a real weight on a real spring, in beats
    stuffed = out and act == 1 and s.since % 8 > 6.4
    st["pop"] += beats
    if s.drop or st["stuffed"] and not stuffed and out:
        st["pop"] = 0.0
    st["stuffed"] = stuffed
    # How far he has burst out: huge on the beat, then smaller a notch at a time like the clockwork
    notch = np.floor(st["pop"] * 2) / 2
    burst = max(0.0, 1 - notch / 2.5) * (1.0 if s.since < 4 else 0.45)
    rest = 0.22 if stuffed else 0.84 if out else 0.1
    if s.drop:
        st["h"][:], st["v"][:] = 0.35, 5.0
    for j in range(2):
        push = 0.0
        if out and not stuffed:
            push = (1.5 if hero.note else 0.0) - (1.7 if ear.kick else 0.0)
            push *= 1 if j == 0 else -1  # the second Jack answers the first
        st["v"][j] += push
        for _ in range(3):
            st["v"][j] += (-32 * (st["h"][j] - rest) - 4.2 * st["v"][j]) * beats / 3
            st["h"][j] += st["v"][j] * beats / 3
        st["h"][j] = np.clip(st["h"][j], 0.02, 1.04)
    st["hop"] += beats
    st["worn"] += beats
    if (hero.note or ear.snap) and out and s.since > 1.5 and st["hop"] > 0.8:
        st["to"] += 1
        st["hop"] = 0.0
        if st["worn"] > 1.9:  # his coat turns over as he lands, but never so often that it flickers
            st["coat"] ^= 1
            st["worn"] = 0.0
    st["post"] += (st["to"] - st["post"]) * (1 - np.exp(-beats / 0.14))
    # The lid: rattles shut, flies right over when he's out
    shut = stuffed or not out
    goal = (0.32 * wound * st["jolt"] if not floating else 0.0) if shut else 1.95
    st["lid"] += (goal - st["lid"]) * (1 - np.exp(-beats / (0.06 if shut else 0.25)))

    # -- Boxes and springs
    rim = -0.55 if out else 0.38
    for j in range(2 if two else 1):
        view = st["views"][(first + 2 * j) % 4]
        u, v, w, turn = view
        h = st["h"][j] * (0.56 if two else 1.0)
        if out:
            squash = rim - 0.22 * ear.thump
            floor = u < -0.93
            stands = 0.875 + 0.25 * (st["post"] if j == 0 else -st["post"])
            under = np.abs((turn - stands + 0.5) % 1.0 - 0.5) < 0.135
            if two:  # only two facing sides of each box, swapping as he hops
                floor &= (turn * 4 + 0.5 - (st["to"] if j == 0 else -st["to"])) % 2 < 1
            rgb[floor] += col["tin"] * 0.85
            rgb[np.abs(u - squash) < 0.07] += col["tin"]
            rgb[(u >= -0.93) & (u < squash)] += col["tin"] * 0.85  # the solid tin corners of the box
            # Thick turquoise turns on his post and on the one diagonally across, so every side sees a spring
            across = np.abs((turn - stands) % 0.5 - 0.25) > 0.115
            coil = (u > squash) & (u < 2 * h - 1)
            phase = ((u + 1) / max(2 * h, 0.2) * (3 if two else 4) + turn - 0.5 * s.since) % 1.0
            rgb[coil & across & (phase < 0.68)] += col["spring"] * (0.7 + 0.3 * ear.thump)
            # thin ones wait on the posts he hops to next
            rgb[coil & ~across & (phase < 0.25)] += col["spring"] * 0.45
        elif not floating and s.opened > 16:
            # The box is built edge by edge through the intro
            built = min(4, 1 + (s.opened - 16) // 12) if not s.drops else 4
            side = (turn * 4).astype(int)
            rgb[(u < -0.93) & (side < built)] += col["tin"] * 0.5
            leak = (u > rim) & (u < rim + np.tan(st["lid"]) * (v + 1)) & (v > -0.8)
            rgb[leak] += col["motley"] * 0.9
        if not floating and (out or s.opened > 32):
            a = st["lid"]
            deep = (v + 1) * np.cos(a) + (u - rim) * np.sin(a)
            sheet = np.abs((u - rim) * np.cos(a) - (v + 1) * np.sin(a)) < 0.075
            if not out or s.since < 4 or act == 1:
                rgb[sheet & (deep > -0.05)] += col["ivory"] * (0.55 + 0.45 * st["jolt"])

    # -- A long breakdown: the lid comes down flat from above and the walls of the box light up under it
    press = 1.3
    if floating and s.calm > 48:
        press = 1.0 - 1.45 * min(1.0, (s.calm - 48) / 72) + 0.07 * st["jolt"]
        u, _, _, turn = st["views"][0]
        rgb[np.abs(u - press) < 0.06] += col["ivory"] * (0.55 + 0.45 * st["jolt"])
        side = (turn * 4).astype(int)
        rgb[(u < -0.93) & (side < (s.calm - 48) // 16)] += col["tin"] * 0.6

    # -- The crank: one brass handle, the notches it has just passed, and its opposite weight
    if not out or act == 1:
        behind = (st["crank"] - st["lap"]) % 1.0
        near = np.minimum(behind, 1 - behind)
        rgb[st["face"] & (near < 0.034)] += col["brass"] * (0.6 if floating else 1.0)
        notch = (st["lap"] * 16 % 1.0 < 0.3) & (behind < 0.32)
        if not floating:
            rgb[st["face"] & notch] += col["brass"] * 0.32
        if s.opened > 8:
            rgb[st["face"] & (np.abs(near - 0.5) < 0.012)] += col["ivory"] * 0.6
    np.minimum(rgb, 1.0, out=rgb)
    rgb *= s.light

    # -- Jack himself, on top of it all
    if out:
        glow = 0.7 + 0.3 * max(hero.level, burst)
        whole = []
        for j in range(2 if two else 1):
            view = st["views"][(first + 2 * j) % 4]
            h = st["h"][j] * (0.52 if two else 1.0)
            size = (0.8 if two else 1.1) + 0.25 * hero.level + (1.25 if two else 1.45) * burst
            if two:
                size *= 1.0 + 0.2 * j * ear.thump
            body, pied = head(view, h, st["post"] if j == 0 else -st["post"], size)
            pied ^= st["coat"] == 1
            a, b = ("motley", "brass") if j == 0 else ("ivory", "tin")
            if burst > 0.7 and not two:
                b = "ivory"
            rgb[body & pied] = col[a] * glow
            rgb[body & ~pied] = col[b] * glow
            whole.append(body)
        if two:
            both = whole[0] & whole[1]
            rgb[both] = col["spring"] * 1.3
            meet = np.count_nonzero(both) > 40
            if meet and not st["met"] and burst == 0:
                st["clash"] = 0.0
            st["met"] = meet
            if st["clash"] < 1.0:  # the crack runs out both ways from where they hit
                u, _, _, turn = st["views"][first]
                here = np.abs((turn - 0.875 - 0.25 * st["post"] + 0.5) % 1.0 - 0.5) < 0.2
                rgb[here & (np.abs(np.abs(u) - 1.05 * st["clash"]) < 0.11)] = col["ivory"]
        st["clash"] += beats
        if s.scene >= 3 and not stuffed:  # juggling, the other way round from his hops
            for i in range(3):
                thrown = juggled(st["views"][first], s.since + i * 8 / 3)
                rgb[thrown] = col["ivory" if i == 0 else "spring"]
                rgb[thrown & whole[0]] = col["tin"]
        if st["bell"] > 0.05:  # bells on the snare, at the far end from his face
            u, v, w, _ = st["views"][first]
            c = RIM[(st["to"] + 2) % 4]
            rgb[(np.abs(u - 0.98) < 0.2) & (np.abs(v - c[0]) + np.abs(w - c[1]) < 0.55)] += col["ivory"] * st["bell"]
    elif floating:
        st["drift"] += beats / 12
        d = st["drift"]
        view = st["views"][0]
        high = min(0.72 + 0.26 * np.sin(d * 2.1), (press + 0.75) / 2)
        body, pied = head(view, high, d, 0.9 + 0.2 * hero.level)
        body &= view[0] < press - 0.1
        rgb[body & pied] = col["motley"] * (0.5 + 0.4 * hero.level) * s.hero_light
        rgb[body & ~pied] = col["spring"] * 0.45 * s.hero_light
        # the slack spring sways far below him
        u, v, w, turn = view
        slack = (u < 2 * high - 1.9) & (np.abs((turn - 0.875 - 0.25 * d + 0.5) % 1.0 - 0.5) < 0.135) & (((u + 1) * 3 + turn - d * 0.7) % 1.0 < 0.22)
        rgb[slack] += col["spring"] * 0.4 * s.light
    np.clip(rgb, 0, 1, out=rgb)
