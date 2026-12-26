"""A prisoner's tally that turns into a way out. In the quiet parts thick chalk strokes are drawn down the
posts, full height, one a bar, front ones first, and the fifth is struck right across the front, while behind them a
crack of blue widens a step every phrase. The song stops dead for a beat and so does the light. When it opens up, the scratches turn on their side and become the rungs of a ladder rushing down past you,
and a sunny dot climbs it hand over hand, one rung for each syllable. When it's up and out, the sun
runs round the top of the cube. Later the wall itself swings open on blue sky, beat after beat.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "1415-rusko-everyday_(netsky_remix)", "artist": "", "bpm": 174, "seconds": 246}
SWATCHES = {"chalk": "#e6ecff", "sky": "#0a5cff", "sun": "#ffb400", "noon": "#fff0a0", "dust": "#5a6488"}
RUNG = 0.5
MARKS = np.array([-0.72, -0.24, 0.24, 0.72], np.float32)


def setup(cube):
    g = Place(cube)
    front, back = g.z > 0.68, g.z < -0.68
    tall = np.abs(g.y) < 0.74
    side = (np.abs(g.x) > 0.68) & ~front & ~back
    u = np.where(side, g.z, g.x).astype(np.float32)
    lean = u + 0.05 * g.y  # chalk is never quite upright
    return {"hero": Hero("voice", 280, 1500), "score": Score(fade=False), "at": g, "u": u,
            "y": g.y.astype(np.float32), "front": front, "tall": tall, "side": side,
            "weight": np.where(front, 1.0, np.where(back, 0.18, 0.55)).astype(np.float32),
            "marks": (np.abs(lean[:, None] - MARKS) < 0.085),
            "post": np.where(g.x > 0, 1, 0), "outer": np.abs(g.y) > 0.86,
            "loud": 0.0, "most": 0.46, "big": False, "open": 0.0, "since": 99.0, "opens": 0, "n": 0,
            "clock": 0.0, "climb": 0.0, "goal": 0.0, "dot": -1.0, "dot_at": -1.0, "hand": 0, "suns": [],
            "kick": 0.0, "snap": 0.0, "bass": 0.0, "quiet": 0.0,
            "stroke": [(g.z > 0) & (g.x < 0) & tall_post(g), (g.z > 0) & (g.x > 0) & tall_post(g),
                       (g.z < 0) & (g.x < 0) & tall_post(g), (g.z < 0) & (g.x > 0) & tall_post(g)],
            "strong": np.where(front, 1.0, np.where(back, 0.5, 0.75)).astype(np.float32), "gap": 0.08,
            "quick": 0.0, "usual": 0.0, "stop": 0.0, "stopped": False, "full": 0.0}


def tall_post(g):
    return (np.abs(g.x) > 0.68) & (np.abs(g.z) > 0.68)


def add(rgb, amount, tone):
    lit = np.flatnonzero(amount)  # most lights are off
    rgb[lit] += amount[lit, None].astype(np.float32) * tone


def render(f, rgb):
    st, c, a = f.state, f.colour, f.audio
    h, y, u, w = st["hero"], st["y"], st["u"], st["weight"]
    s = st["score"].follow(f, h)
    ear, beats, dt = s.ear, f.dt / s.span, f.dt
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(loud=0.0, big=False, open=0.0, since=99.0, opens=0, clock=0.0, quiet=0.0, dot=-1.0, dot_at=-1.0,
                  quick=0.0, usual=0.0, stopped=False, full=0.0)
        st["suns"].clear()

    # --- is the song wide open? Its own loudness says so, whatever the deck knows
    wave = a.wave
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean())) if wave is not None and len(wave) else 0.4 * f.energy
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-dt / 0.30))
    st["most"] = max(st["loud"], st["most"] * np.exp(-dt / 400), 0.42)
    share = st["loud"] / st["most"]
    st["since"] += beats
    # The song stops dead for a beat or so, then everything lands at once
    st["quick"] += (now - st["quick"]) * (1 - np.exp(-dt / 0.05))
    landed = False
    if not st["stopped"]:
        st["usual"] += (now - st["usual"]) * (1 - np.exp(-dt / 0.5))
        if st["quick"] < 0.4 * st["usual"] and st["usual"] > 0.38 * st["most"]:
            st.update(stopped=True, stop=0.0)
    else:
        st["stop"] += dt
        if st["quick"] > 0.75 * st["usual"]:
            st["stopped"], landed = False, st["stop"] > 0.25
        elif st["stop"] > 2:
            st.update(stopped=False, usual=st["quick"])
    st["full"] = st["full"] + beats if share > 0.74 else 0.0
    if landed or not st["big"] and st["full"] > 3 and (ear.kick or ear.beat):
        again = st["big"] and st["since"] > 8
        st.update(big=True, since=0.0, n=(st["n"] // 32 + 1) * 32 if again else 0, opens=st["opens"] + (not again),
                  open=1.0, dot=-0.6, dot_at=-1.0)
    elif st["big"] and share < 0.52 and st["since"] > 4 and not st["stopped"]:
        st.update(big=False, clock=0.0, quiet=0.0)
    st["open"] += (st["big"] - st["open"]) * (1 - np.exp(-beats / (0.08 if st["big"] else 1.0)))
    opened = st["open"]
    st["clock"] += beats
    if ear.beat:
        st["clock"] = float(round(st["clock"]))
        st["n"] += 1
        st["goal"] += RUNG / 2
    st["quiet"] = 0.0 if st["big"] else st["quiet"] + beats
    st["kick"] = 1.0 if ear.kick or ear.beat else st["kick"] * np.exp(-beats / 0.4)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.35)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-beats / 0.15))
    st["climb"] += (st["goal"] - st["climb"]) * (1 - np.exp(-beats / 0.16))

    # --- inside: the tally and the crack of blue
    if opened < 0.97:
        dim = alive * (1 - opened)
        bar, part = divmod(st["clock"] / 4, 1.0)
        count = int(bar) % 5
        reach = 1.05 - 2.3 * min(1.0, part * 3)  # the chalk comes down the post
        beat = (0.70 + 0.30 * st["kick"]) * (1 - 0.5 * min(1.0, st["quiet"] / 64))  # the chalk wears out as the blue grows
        for i in range(min(count + 1, 4)):
            line = st["stroke"][i]
            if i == count:
                line = line & (y > reach)
            add(rgb, line * st["strong"] * dim * (1.0 if i == count else 0.20) * beat, c["chalk"])
        wide = 0.08 + 0.11 * min(6, int(st["quiet"] // 14))
        st["gap"] += (wide - st["gap"]) * (1 - np.exp(-beats / 0.3))
        gap = st["gap"] * (0.92 + 0.16 * h.level)
        crack = np.clip((gap - np.abs(u)) * 25, 0, 1) * ~st["tall"]
        add(rgb, crack * w * dim * (0.60 + 0.35 * h.level), c["sky"])
        if count == 4:  # the fifth goes straight through the other four
            across = -1.1 + 2.8 * part  # one long streak
            slash = st["front"] & ~st["tall"] & (np.abs(u - across + 0.3) < 0.3)
            rgb[slash] = c["chalk"] * (dim * 0.9)
        # the singer is let in through it
        add(rgb, (np.abs(np.abs(u) - gap) < 0.06) * ~st["tall"] * st["front"] * dim * h.shine, c["noon"])

    # --- out: the ladder, the tally at full speed, the open wall and the winding stair
    if opened > 0.03:
        on = opened * alive
        n, phase = st["n"], float(getattr(a, "beat", 0.0))
        scene = (n // 32 + 2 * (st["opens"] > 1)) % 4
        hit = 0.55 + 0.45 * st["kick"]
        if scene == 0 or scene == 3:
            turn = st["at"].quarter * RUNG / 4 if scene == 3 else 0.0
            place = (y + st["climb"] + turn) / RUNG % 1.0
            fresh = max(0.0, 1 - st["since"] / 8)  # brightest as it opens
            rung = place < 0.33 + 0.12 * fresh
            hit = max(hit, min(1.0, 2 * fresh))
            add(rgb, rung * st["strong"] * on * hit, c["chalk"])
            add(rgb, ~rung * st["tall"] * st["front"] * on * (0.10 + 0.30 * st["bass"]), c["sky"])
            if scene == 3:  # the stair's treads run along the rails
                tread = np.floor((u + 1) * 4) % 4 == n % 4
                add(rgb, tread * ~st["tall"] * st["front"] * on * (0.4 + 0.5 * st["snap"]), c["sun"])
        elif scene == 1:
            k = n % 8
            for i in range(4):
                if i <= k:
                    fresh = i == k
                    add(rgb, st["marks"][:, i] * ~st["tall"] * w * on * (1.0 if fresh else 0.6), c["chalk"])
            stack = np.floor((y + 1) * 4)  # and the posts keep count
            add(rgb, (st["tall"] & (stack <= k) & ((y + 1) * 4 % 1 < 0.62)) * w * on * (0.45 + 0.5 * (stack == k)), c["sun"])
            if 4 <= k:
                across = -1.1 + 2.4 * min(1.0, (k - 4 + phase) * 2)
                add(rgb, (~st["tall"] & st["front"] & (u < across)) * on * (0.45 + 0.5 * st["kick"]), c["noon"])
            add(rgb, (~st["tall"] & st["outer"] & st["front"]) * on * (0.22 + 0.5 * st["bass"]), c["sky"])
        else:
            swing = (n % 2 + phase) / 2
            door = 1.15 * (1 - (1 - swing) ** 2)
            gap = np.abs(u)
            tone, old = (c["sky"], c["sun"]) if n // 2 % 2 else (c["sun"], c["sky"])
            add(rgb, ((gap < door) & ~st["tall"]) * w * on * (0.4 + 0.35 * st["bass"]), tone)
            add(rgb, ((gap >= door) & ~st["tall"] & st["front"]) * on * 0.35, old)
            add(rgb, (np.abs(gap - door) < 0.09) * w * on, c["chalk"])
            place = (y + st["climb"]) / RUNG % 1.0
            add(rgb, ((place < 0.4) & st["tall"]) * w * on * (0.35 + 0.55 * st["snap"]), c["chalk"])
        if st["since"] < 1.5:  # the wall flies apart from the crack
            d = np.abs(np.abs(u) - 1.3 * st["since"])
            add(rgb, (d < 0.14) * on * (1.5 - st["since"]), c["noon"])

    # --- the sunny dot, hand over hand
    if h.note and st["big"]:
        st["hand"] ^= 1
        st["dot"] += 0.34
        if st["dot"] > 1.05:
            st["suns"] = st["suns"][-1:] + [[0.0, st["hand"]]]
            st["dot"] = st["dot_at"] = -1.0
    st["dot_at"] += (st["dot"] - st["dot_at"]) * (1 - np.exp(-beats / 0.12))
    if opened > 0.03:
        grip = st["front"] & (np.abs(st["at"].x) > 0.68) & (st["post"] == st["hand"])
        far = np.abs(y - st["dot_at"])
        rgb[grip & (far < 0.44)] *= 0.05
        add(rgb, grip * np.clip((0.30 - far) * 12, 0, 1) * opened * alive * 1.1, c["sun"])
        add(rgb, grip * (far < 0.10) * opened * alive * 0.6, c["noon"])
    for sun in st["suns"]:
        sun[0] += beats
        gone = np.abs(st["at"].x - (1 if sun[1] else -1)) + (1 - st["at"].z)
        ray = (y > 0.7) & (gone < 2.2 * sun[0])
        rgb[ray] *= 1 - max(0.0, 1 - sun[0] / 4) * 0.9
        add(rgb, ray * w * max(0.0, 1 - sun[0] / 4) * alive, c["sun"])
    st["suns"] = [x for x in st["suns"] if x[0] < 4]
    if st["stopped"]:  # not a light on
        rgb *= np.exp(-st["stop"] / 0.03)
