"""A cosmic egg. A dark oval hangs in the cube, seen only as the hole it makes in a haze of violet dust,
and it rocks as if something is turning over inside. Every twitch of the bass drives a crooked magenta
crack a step further round the shell. At the drop the shell bursts off through the corners and what hatches
has six arms: each stab of sound throws one out from the middle to rake a different edge with a spiked claw,
which grips for as long as the sound holds and is snatched back to a point. Later all six take hold at once
and it walks round the frame, then strikes in opposite pairs while bits of eggshell circle it. In the quiet
the shell closes again. The second beast is born ice blue with magenta claws, the first the other way round."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score, turned

API = 1
SONG = {"title": "Cosmic (Original Mix)", "artist": "Eptic", "bpm": 175, "seconds": 241}
SWATCHES = {"crack": "#ff0a8c", "dust": "#3a18c8", "claw": "#38e4ff", "bone": "#f2ecff", "flesh": "#a010ff"}
HEX = ((0, 4), (4, 6), (6, 7), (3, 7), (1, 3), (0, 1))  # where six feet stand, a crooked ring


def setup(cube):
    pairs = [(a, a ^ b) for a in range(8) for b in (1, 2, 4) if a < a ^ b]
    g = Place(cube)
    edges = []
    for a, b in pairs:
        idx, along = cube.route(a, b)
        edges.append((idx, (along - 0.5) * 2.6 + 0.26 * (g.lane[idx] - 0.5)))  # each strip a little off: raked
    far = [pairs.index(tuple(sorted((7 - a, 7 - b)))) for a, b in pairs]
    ring = [pairs.index(p) for p in HEX]
    cell = np.zeros(cube.n)
    for part in cube.runs:
        n = part.stop - part.start
        cell[part] = g.grain[part.start + np.arange(n) // 12 * 12]
    return {"hero": Hero("stab", 280, 1800), "bass": Hero("bass", 45, 200), "score": Score(), "at": g,
            "xyz": cube.xyz.astype(np.float32), "edges": edges, "far": far, "ring": ring, "cell": cell,
            "arms": [[9.0, 9.0, i, 0.0, 0.0] for i in range(6)],  # beats out, beats letting go, edge, place, reach
            "next": 0, "wait": 0.0, "crack": 0.05, "kick": 0.0, "clock": 0.0, "shell": 1.0, "step": 0.0, "steps": 0}


def egg(p, size=1.0):
    """About how many metres outside the shell each light is. Narrower at the top."""
    y = p[:, 1] / 1.85
    wide = 1.72 * (1 - 0.13 * y)
    r = np.sqrt((p[:, 0] ** 2 + p[:, 2] ** 2) / wide**2 + y**2)
    return (r - size) * 1.7


def block(d, half, edge=0.015):
    return np.clip(0.5 + (half - d) / (2 * edge), 0, 1)


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h, bass = st["hero"], st["bass"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    bass.hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        for arm in st["arms"]:
            arm[0] = arm[1] = 9.0
    st["clock"] += beats * (-1 if f.reverse else 1)
    awake = min(1.0, 0.3 + 1.7 * f.energy)
    hatched = s.since < 900 and s.storm > 0.42
    if s.drop:
        st.update(shell=0.0, crack=0.05, next=0, wait=0.0)
    if not hatched:
        st["shell"] = min(1.0, st["shell"] + beats / 8)
    st["kick"] *= np.exp(-beats / 0.30)

    # --- the egg ---------------------------------------------------------------------------
    if st["shell"] > 0.01 and not hatched:
        if bass.note:
            st["crack"] = st["crack"] + 1 / 22 if st["crack"] < 3 else 3.0
            st["kick"] = 1.0
        t, k = st["clock"], st["kick"]
        p = turned(st["xyz"], yaw=t * TAU / 96, pitch=0.16 * np.sin(t * TAU / 32) + 0.05 * k, roll=0.20 * np.sin(t * TAU / 24) - 0.06 * k)
        d = egg(p, 1.0 - 0.10 * (1 - st["shell"]) + 0.03 * k)
        near = np.clip(1 - d / 0.42, 0, 1) * (d > 0)
        rim = block(np.abs(d - 0.035), 0.05)
        grain = 0.35 + 0.65 * (g.grain > 0.5)
        rgb += c["dust"] * ((0.50 * near**2 * grain + 0.60 * rim * (0.6 + 0.6 * k)) * awake * st["shell"])[:, None]
        # Cracks: crooked lines round the shell, drawn a step at a time. Each lap starts another.
        round_ = np.arctan2(p[:, 2], p[:, 0]) / TAU % 1.0
        for lap in range(3):
            shown = st["crack"] - lap
            if shown <= 0:
                break
            u = (round_ + 0.37 * lap) % 1.0
            zig = np.abs((u * (5 + 2 * lap)) % 1 - 0.5) * 4 - 1
            line = (0.0, 0.62, -0.66)[lap] + 0.36 * zig + 0.35 * np.sin(TAU * u)
            on = u < min(shown, 1.0)
            wide = 0.09 + 0.05 * k
            seam = block(np.abs(p[:, 1] - line), wide) * on
            tip = seam * (u > shown - 0.07) * (shown < 1.02)
            rgb *= (1 - seam)[:, None]
            rgb += c["crack"] * (seam * (0.62 + 0.75 * k) * awake * st["shell"])[:, None]
            rgb += c["bone"] * (tip * (0.35 + 0.8 * k) * awake * s.hero_light)[:, None]
        # Something inside is trying an arm, before it's born
        if h.note and s.drive > 0.5 and st["wait"] <= 0:
            st["wait"] = 1.9
            st["next"] = (st["next"] + 5) % 12
            st["arms"][0][:] = [0.0, 0.25, st["next"], 0.0, 0.35]
    first = s.drops % 2 == 1 or not s.drops
    limb, claw = (c["crack"], c["claw"]) if first else (c["claw"], c["crack"])

    # --- it hatches ----------------------------------------------------------------------------
    if s.since < 4:
        t = s.since
        p = turned(st["xyz"], yaw=0.5 * t, roll=0.3 * t)
        d = np.abs(egg(p, 0.86 + 0.40 * (1 - np.exp(-t / 0.9))))
        piece = (d < 0.13 + 0.05 * t) * (st["cell"] > 0.16 * t)
        rgb += (c["bone"] * np.exp(-t / 0.5) + c["flesh"] * 0.9) * (1.15 * piece * np.exp(-t / 1.4))[:, None]

    # --- six arms ---------------------------------------------------------------------------------
    kind = (s.scene + (s.drops > 1)) % 3 if hatched else 0
    st["wait"] -= beats
    arms = st["arms"]
    if hatched:
        def stab(edge, place, reach):
            free = max(range(6), key=lambda i: arms[i][0] + arms[i][1])
            arms[free][:] = [0.0, 0.0, edge, place, reach]
        if s.drop:
            for i in range(6):
                arms[i][:] = [-0.12 * i, 0.0, st["ring"][i], 0.0, 1.25]
            st["wait"] = 1.2
        elif kind == 1:  # it walks: every second beat three feet let go and step on
            if ear.beat and ear.beats % 2 == 0:
                st["steps"] += 1
                for i in range(6):
                    if (i + st["steps"]) % 2:
                        arms[i][:] = [0.0, 0.0, st["ring"][(i + st["steps"] // 2) % 6], (-0.55, 0.0, 0.55)[(st["steps"] + i) % 3], 0.85]
            if h.note and st["wait"] <= 0:
                st["wait"] = 0.7
                st["kick"] = 1.0
        elif (h.note or ear.snap or ear.kick or ear.beat and st["wait"] < -0.9 and s.drive > 0.4) and st["wait"] <= 0:
            st["wait"] = 0.45
            st["next"] = e = (st["next"] + 5) % 12
            place = (f.cube.rng.random() - 0.5) * 0.9
            big = 0.95 + 0.45 * h.level
            stab(e, place, big)
            if kind == 2:
                stab(st["far"][e], -place, big)
    for i, arm in enumerate(arms):
        arm[0] += beats
        held = h.on and arm[0] < 2.0 or hatched and kind == 1
        if arm[0] > 0.55 and not held:
            arm[1] += beats
        out, gone, edge, place, reach = arm
        q = (1 - np.exp(-max(out, 0) / 0.07)) * np.clip(1 - max(0, gone - 0.10) / 0.40, 0, 1) ** 0.7
        ghost = np.exp(-max(0, gone - 0.45) / 0.5)
        if hatched:  # between blows it keeps hold of the frame with its toes
            ghost, q = max(ghost, 0.42 + 0.3 * ear.thump), max(q, 0.34 / reach)
        if out <= 0 or ghost < 0.04:
            continue
        idx, along = st["edges"][edge]
        shake = 0.035 * np.sin(st["clock"] * TAU * 4 + i) * (gone <= 0)
        d = np.abs(along - place - shake)
        size = reach * max(q, 0.04)
        x = d / size
        palm = block(x, 0.20, 0.02)
        spikes = np.maximum(block(np.abs(x - 0.42), 0.11, 0.02), np.maximum(block(np.abs(x - 0.70), 0.065, 0.02), block(np.abs(x - 0.90), 0.035, 0.02)))
        tense = (1.0 if kind != 1 else 0.60 + 0.6 * st["kick"]) * ghost * s.hero_light * awake
        dim = np.clip(palm + spikes, 0, 1) * min(1.0, 2.4 * ghost)
        rgb[idx] *= (1 - dim)[:, None]
        rgb[idx] += (0.35 * c["bone"] + 0.65 * claw) * (1.3 * palm * tense)[:, None]
        rgb[idx] += limb * (1.35 * spikes * tense)[:, None]
    if hatched and kind == 2:  # broken shell going round it, tipped over
        t = st["clock"]
        p = turned(st["xyz"], yaw=t * TAU / 16, roll=0.55)
        a = np.arctan2(p[:, 2], p[:, 0]) / TAU % 1.0
        bits = block(np.abs(p[:, 1]), 0.17) * ((a * 5) % 1 < 0.55)
        rgb += c["flesh"] * (0.75 * bits * awake * (1 - 0.5 * h.shine))[:, None]
    if hatched:  # its heart, felt in the dust at the corners
        heart = (g.arm < 0.20) * (g.grain > 0.55)
        rgb += c["dust"] * (0.8 * ear.thump * heart)[:, None]
    rgb *= max(s.light, 0.02)
