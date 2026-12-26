"""A rain god walks on the clouds. You never see him, only where his weight lands: a bar of cold
light where a sole presses the top ring, heel to toe, and slate-blue drops squeezed out of the
posts under that foot. Everywhere else stays dry and black. Thunder cracks along the ring.

In the breakdowns only one post is wet, and
when the music draws breath the rain dries up altogether.

At the drop fat white beads hang frozen on every post at once, shivering with the bass, and then
fall upwards, faster and faster, and burst on the underside of the ring. The second time he stamps
on the floor instead: white rings race out over it and water crowns leap up all four posts. The
third time the rain blows sideways round the whole frame. The fourth, rain from the floor and rain
from the roof meet in the middle. Every eight bars he holds it all still again. When the bass leaves he stands
still and nearly everything goes dry; the moment it stirs again rain breaks on all four posts and thunder rolls
round both rings, before he has even landed. While he's down the sky keeps rolling: slate thunder spreads along the
beams from the middle of the front, jumping with the drum, and freezes with the beads.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rain God", "artist": "Dawn Wall", "bpm": 175, "seconds": 267}
SWATCHES = {"slate": "#2f62b8", "rain": "#5c9cff", "bead": "#f2f7ff"}
STEPS = ((-0.95, 0.35), (0.95, -0.35), (0.35, 0.95), (-0.35, -0.95))  # left, right, front, back
HEAD = ((0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0))  # which way the toes point


def setup(cube):
    at = Place(cube)
    posts = np.flatnonzero((np.abs(at.x) > 0.66) & (np.abs(at.z) > 0.66))  # posts and corner pieces
    ground = np.flatnonzero(at.y < -0.86)
    puddle = [np.hypot(cube.xyz[ground, 0] - a * 1.3, cube.xyz[ground, 2] - b * 1.3).astype(np.float32)
              for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]  # from each post, in the order of the quarters
    return {
        "ground": ground, "puddle": puddle,
        "hero": Hero("bass", 40, 200), "score": Score(fade=False), "at": at,
        "p": np.asarray(cube.xyz, np.float32), "posts": posts, "q": at.quarter[posts],
        "ring": (at.y > 0.86), "floor": (at.y < -0.86),
        "lane": at.lane[posts], "h": at.up[posts],
        "fall": 0.0, "pace": 0.0, "step": 0, "wet": np.zeros(4), "beats": 0.0,
        "go": 0.0, "splash": np.full(4, 9.0), "flare": 0.0, "pick": 0, "turn": 0.0, "count": 0, "crack": 9.0,
        "low": 0.0, "hole": 0.0, "usual": 0.0, "top": 0.0, "heard": 0.0, "drops": 0, "since": 99.0,
        "body": 0.0, "heavy": 0.0, "slam": 0.0, "storm": 0.0, "roll": 0.0, "ahead": np.hypot(at.x, at.z - 0.95).astype(np.float32),
        "thin": 0.0, "dry": 0.0, "near": 0.0, "crown": np.zeros(4), "ringing": 9.0, "hit": 0.0,
    }


def landed(f, m, need=2.5):
    """True as the bass slams back in after a hole. Nothing else about a drop is this sharp."""
    wave, dt = f.audio.wave, f.dt
    if f.discontinuity:
        m.update(low=0.0, hole=0.0, usual=0.0, heard=0.0, drops=0, since=99.0,
                 body=0.0, heavy=0.0, slam=0.0, thin=0.0, near=0.0)
    if dt <= 0 or wave is None or len(wave) < 64:
        return False
    mono = np.asarray(wave).mean(axis=1)
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)), 1024)) / len(mono)
    now, loud = float(np.sqrt(np.square(spec[6:29]).sum())), float(np.sqrt(np.square(mono).mean()))
    m["heard"] += dt
    m["since"] += dt / f.state["score"].span
    m["low"] += (now - m["low"]) * (1 - np.exp(-dt / 0.03))
    low = m["low"]
    hit = (m["heard"] > 4 and m["since"] > 24 and m["hole"] < 0.3 * low and low > 0.6 * m["top"]
           and loud > 1.3 * m["usual"] and low > need * m["usual"])
    # or after two bars and more without any weight, even when the rest stayed loud
    hit = hit or (m["thin"] > 9 and m["since"] > 24 and low > 0.55 * m["top"] and m["hole"] < 0.45 * low)
    m["hole"] += (low - m["hole"]) * (1 - np.exp(-dt / 0.45))
    m["usual"] += (loud - m["usual"]) * (1 - np.exp(-dt / 4))
    m["top"] = max(m["top"] * np.exp(-dt / 200), low)
    m["near"] += (loud - m["near"]) * (1 - np.exp(-dt / 0.35))
    m["body"] += (low - m["body"]) * (1 - np.exp(-dt / 0.6))
    m["thin"] = m["thin"] + dt / f.state["score"].span if m["body"] < 0.33 * m["top"] else 0.0
    m["heavy"] = m["heavy"] + dt / f.state["score"].span if m["body"] > 0.55 * m["usual"] else 0.0
    if hit:
        m["drops"] += 1
        m["since"], m["slam"] = 0.0, low
    elif 3 < m["since"] < 14 and m["body"] < 0.35 * m["slam"]:
        m["drops"] -= 1  # one boom in a quiet stretch, not the drop
        m["since"], m["slam"] = 99.0, 0.0
    elif not m["drops"] and m["heavy"] > 16:
        m["drops"], m["since"], hit = 1, 0.0, True  # mixed in halfway: the bass has been here all along
        m["slam"] = 0.0
    return bool(hit)


def sole(p, step, grow):
    """Where a foot longer than the cube is wide touches: a long oval and five toes, seen on a ring."""
    (x, z), (a, b) = STEPS[step], HEAD[step]
    u, v = (p[:, 0] - x) * a + (p[:, 2] - z) * b, -(p[:, 0] - x) * b + (p[:, 2] - z) * a
    foot = (u / 1.05) ** 2 + (v / (0.50 + 0.12 * u)) ** 2 < grow
    toes = (u > 1.15) * (u < 1.60) * (np.abs(v) < 0.75) * ((v * 3.4) % 1.0 < 0.62) * (grow > 0.6)
    return foot | toes


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h = m["hero"]
    s = m["score"].follow(f, h)
    ear, p, at, beats = s.ear, m["p"], m["at"], dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        m.update(go=0.0, crack=9.0, beats=0.0)
        m["wet"][:], m["splash"][:] = 0, 9.0
    if landed(f, m):
        m.update(beats=0.0, pace=0.0, crack=0.0, flare=1.0, hit=1.0, ringing=0.0, go=1.0)
        m["crown"][:] = 1.0
    up = m["drops"] > 0 and (m["since"] < 6 or m["thin"] < 3 and s.calm < 2.5)
    m["go"] += ((1.0 if up else 0.0) - m["go"]) * (1 - np.exp(-beats / (0.12 if up else 0.8)))
    go, move = m["go"], max(0, m["drops"] - 1) % 4  # what he does this time
    two = move == 1
    m["hit"] *= np.exp(-beats / 2.0)
    # the rain dries up as the music draws breath, and between drops it is thin anyway
    breath = np.clip((m["near"] / max(m["usual"], 1e-3) - 0.62) / 0.3, 0, 1)
    m["dry"] += (breath * (1.0 if not m["drops"] else 0.7) - m["dry"]) * (1 - np.exp(-beats / 0.8))
    m["beats"] += beats * (go > 0.05)
    # the bass stirring in a quiet part: rain on every post at once. Without it hardly any light is left
    full = np.clip((ear.rumble - 0.33) / 0.15, 0, 1) * np.clip((f.energy - 0.4) / 0.3, 0, 1)
    m["storm"] += (full - m["storm"]) * (1 - np.exp(-beats / (0.12 if full > m["storm"] else 1.2)))
    storm = m["storm"] * (1 - go)
    hush = 1 - (1 - go) * (1 - m["storm"]) * 0.45 * min(1.0, s.calm / 3)
    alive *= hush
    m["dry"] = max(m["dry"], storm)

    # --- the feet: a new step every four beats, slow and heavy
    m["count"] += beats / 4
    if m["count"] >= 1:
        m["count"] -= 1
        m["step"] = (m["step"] + 1) % 4
        m["crack"] = 0.0
    m["crack"] += beats
    part = m["count"]
    press = min(1.0, part / 0.06) * np.clip((1 - part) / 0.12, 0, 1)
    under = sole(p, m["step"], press)
    plane = m["floor"] if two and go > 0.5 else m["ring"]
    weight = np.exp(-part / 0.35)
    foot = under * plane * press * alive * (go + (1 - go) * (0.35 + 0.65 * m["dry"]))
    rgb += (c["slate"] * (0.50 + 0.5 * weight) + c["bead"] * (0.55 * weight))[None] * (foot * (1 - 0.45 * go))[:, None]
    # thunder runs away from the foot round the ring it stands on
    far = np.hypot(p[:, 0] - STEPS[m["step"]][0], p[:, 2] - STEPS[m["step"]][1])
    run = np.clip(1 - np.abs(far - m["crack"] * 1.5) / 0.14, 0, 1) * np.clip(1.2 - m["crack"] / 2, 0, 1)
    rgb += c["rain"] * (run * plane * alive * 0.7)[:, None]
    if storm > 0.03:
        roll = np.clip((0.40 - (far / 0.8 - 1.6 * m["crack"]) % 1.0) * 9, 0, 1) * (m["ring"] | m["floor"])
        rgb += c["rain"] * (roll * storm * alive * (0.45 + 0.55 * ear.thump))[:, None]

    if go > 0.03 and move != 2:  # while he's down the sky rolls too, outwards from the middle of the front
        still = m["beats"] % 32 < 4
        m["roll"] += beats * (0.0 if still else 0.5)
        roll = np.clip((0.50 - (m["ahead"] / 0.9 - m["roll"]) % 1.0) * 9, 0, 1) * (m["ring"] | (m["floor"] & (not two)))
        rgb += c["rain"] * (roll * go * alive * (0.38 + 0.10 * ear.rumble + 0.40 * ear.thump))[:, None]

    # --- the rain, on the posts under the foot
    x, z = STEPS[m["step"]]
    post_x, post_z = np.array([1, -1, -1, 1]), np.array([1, 1, -1, -1])  # the post in each quarter
    near = np.clip(1.9 - np.hypot(post_x * 1.2 - x, post_z * 1.2 - z), 0, 1) > 0.3
    if m["drops"]:  # one post only once he has shown what he can do
        near = np.arange(4) == m["step"]
    if storm > 0.4:
        near, press = np.ones(4, bool), 1.0
    m["wet"] += (near * press - m["wet"]) * (1 - np.exp(-beats / np.where(near, 0.3, 2.2)))
    idx, up01, lane, q = m["posts"], m["h"], m["lane"], m["q"]
    col = np.zeros((len(idx), 3), np.float32)
    if go < 0.98:
        m["fall"] += beats * 0.42
        gap = (up01 * 1.3 + m["fall"] + lane * 0.9) % 1.0  # 0 at a drop's nose, its tail above it
        drop = np.where(gap < 0.045 + 0.20 * storm, 1.0, np.clip(1 - gap / 0.42, 0, 1) ** 2 * 0.5)
        fallen = up01 > 1.0 - 1.4 * np.minimum(1, m["wet"][q] * 1.2)
        wet = m["wet"][q] * fallen * (1 - go) * alive * m["dry"]
        col += c["rain"] * (drop * wet * 0.95)[:, None] + c["bead"] * ((gap < 0.045) * wet * 0.45)[:, None]
        # and where it lands, the floor rings
        for k in range(4):
            if near[k] and ear.beat and m["splash"][k] > 1.5:
                m["splash"][k] = 0.0
        m["splash"] += beats
        for k in np.flatnonzero(m["splash"] < 1.6):
            wave = np.clip(1 - np.abs(m["puddle"][k] - 0.2 - 0.75 * float(m["splash"][k])) / 0.06, 0, 1)
            rgb[m["ground"]] += c["rain"] * (wave * (1 - m["splash"][k] / 1.6) * (1 - go) * alive * m["wet"][k])[:, None]

    # --- held still, then let go
    if h.note:
        m["flare"], m["pick"] = 1.0, (m["pick"] + 1) % 3
    m["flare"] *= np.exp(-beats / 0.7)
    if go > 0.02:
        phrase = m["beats"] % 32
        held = phrase < 4
        goal = 0.0 if held else 0.16 + 0.46 * min(1.0, (phrase - 4) / 20)
        m["pace"] += (goal - m["pace"]) * (1 - np.exp(-beats / (0.15 if held else 1.0)))
        m["fall"] += beats * m["pace"] * go
        shiver = 0.02 * h.level * np.sin(40 * f.t + 9 * lane) if held else 0.0
        gain, fat = go * alive, 0.24 * m["hit"]
        if move == 1:
            # stamped flat: rings race out over the floor and crowns of water leap up the posts
            if ear.beat and not held:
                k = m["pick"] = (m["pick"] + 1) % 4
                m["crown"][k] = m["crown"][(k + 2) % 4] = 1.0
                m["ringing"] = 0.0
            m["ringing"] += beats
            if not held:
                m["crown"] *= np.exp(-beats / 1.1)
            tall = (0.06 + 0.90 * m["crown"] ** 0.8)[q] * (0.86 + 0.14 * np.sin(lane * 40 + (0 if held else 1) * m["fall"] * 20))
            jet = up01 < tall
            tip = jet & (up01 > tall - 0.20)
            broken = (up01 * 9 - m["fall"] * 5 + lane * 3) % 1.0 < 0.62
            col += c["bead"] * (tip * gain * (0.85 + 0.4 * m["flare"]))[:, None]
            col += c["rain"] * (jet & ~tip & (broken | (m["hit"] > 0.4))).astype(np.float32)[:, None] * (0.62 * gain)
            r = np.maximum(np.abs(p[:, 0]), np.abs(p[:, 2])) * 0.3 + np.abs(at.arm - 1) * 1.0
            wave = np.abs(r % 0.9 - (0.55 * m["ringing"] + 0.1) % 0.9) < 0.13 + 0.25 * m["hit"]
            rgb += c["bead"] * (wave * m["floor"] * gain * (0.35 + 0.65 * np.exp(-m["ringing"] / 0.8)))[:, None]
        elif move == 2:
            # sideways: one gale of rain round the whole frame, slanting as it crosses the posts
            m["turn"] += beats * (0.5 * m["pace"]) * go
            spot = (at.around * 12 + at.up * 2.5 - m["turn"] * 3 + 0.018 * h.level * np.sin(40 * f.t + 9 * at.lane) * held) % 1.0
            head = spot > 0.70 - fat
            tail = np.clip((spot - 0.18) / 0.52, 0, 1) * ~head * min(1.0, 3 * m["pace"])
            low = np.where(at.up > 0.5, 1.0, 0.8)
            rgb += c["bead"] * (head * gain * low * (0.62 + 0.45 * m["flare"]))[:, None]
            rgb += c["rain"] * (tail * gain * 0.5)[:, None]
        else:
            if move == 3:  # from both ends at once, meeting in the middle
                way = 1 - np.abs(2 * up01 - 1)
                spots = way * 1.5
            else:
                spots = up01 * 3.0
            flow = spots - m["fall"] * 2.2 + 0.25 * (q % 2) * (move == 0) + shiver
            gap = flow % 1.0  # its nose is at the top now
            size = 0.32 + 0.12 * ear.thump + fat
            bead = gap > 1 - size
            streak = np.clip(1 - (1 - size - gap) / (0.02 + 1.1 * m["pace"]), 0, 1) * ~bead * min(1, m["pace"] * 4)
            row = np.floor(flow).astype(int) % 3
            lit = 0.72 + 0.75 * m["flare"] * ((row == m["pick"]) | (m["hit"] > 0.3))
            col += c["bead"] * (bead * lit * gain)[:, None]
            col += c["rain"] * (streak * 0.55 * gain)[:, None]
            if move == 3:
                clash = np.abs(up01 - 0.5) < 0.05 + 0.16 * ear.thump
                col += c["bead"] * (clash * gain * (0.25 + 0.75 * ear.thump) * (not held))[:, None]
            if not held:  # splashing on the underside of the ring, or on both rings
                burst = ear.thump * min(1.0, 0.45 + m["pace"]) * (at.arm < 0.30 + 0.70 * (1 - ear.thump))
                burst = burst * ((at.grain > 0.45) if move == 0 else (at.grain > 0.7)) * (m["ring"] | (m["floor"] & (move == 3)))
                rgb += (0.5 * c["rain"] + 0.6 * c["bead"]) * (burst * gain)[:, None]
    rgb[idx] += col
