"""Scheherazade and the next instalment. By night a curved steel blade hangs from the roof on one thread and
sinks a notch a bar, over a little rosewater lamp on the floor that is still talking: every word runs out from
the lamp along the floor and up the side posts, and stops where it meets the steel. Just before the blade lands
an apricot line is drawn round the floor, and up it goes for another night. In the breakdown it comes all the way
down. The drop is the morning she finishes: the blade jumps to the roof, breaks, and falls as petals that drift
up on the floor. Every eight bars is another tale: petals, a scimitar turning on the snares, a page of words.
After the second drop the petals are blown round the cube instead of falling.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "N.E.X.T E.P.I.S.O.D.E", "artist": "Phibes", "bpm": 174, "seconds": 274}
SWATCHES = {"steel": "#5f86b8", "edge": "#e6f3ff", "rose": "#ff3f7d", "apricot": "#ff9a45", "wine": "#8a0f3c"}
R2 = np.float32(np.sqrt(0.5))
PETALS = 13
NIGHT = 64  # beats from one dusk to the next


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    rng = cube.rng
    floor = y < -0.95
    # How far a word has walked from the lamp: along two floor edges, then up the posts at their ends
    walk = np.full(cube.n, -9.0, np.float32)
    a = floor & (z > 0.95)
    b = floor & (x > 0.95) & (z <= 0.95)
    walk[a], walk[b] = 1.3 - x[a], 1.3 - z[b]
    for side in ((x < -0.95) & (z > 0.95), (x > 0.95) & (z < -0.95)):
        up = side & (y > -0.95)
        walk[up] = 2.6 + y[up] + 1.3
    # The floor in hand-sized cells, each with its own turn to be covered
    cell = (np.floor((x + 1.4) / 0.17) * 31 + np.floor((z + 1.4) / 0.17)).astype(int)
    thread = (x > 1.3) & (z > 1.2) & (np.abs(y) < 0.94)
    return {
        "voice": Hero("voice", 300, 1500), "score": Score(fade=False), "x": x, "y": y, "z": z, "floor": floor,
        "u": (x - z) * R2, "v": (x + z) * R2, "walk": walk, "turn": rng.random(1000)[cell % 1000],
        "tint": rng.random(1000)[(cell * 7 + 3) % 1000], "thread": thread,
        "lamp": np.sqrt((x - 1.15) ** 2 + (y + 1.15) ** 2 + (z - 1.15) ** 2),
        "flame": (x > 0.95) & (z > 0.95),
        "side": np.arange(PETALS) * 4 / PETALS + 0.5 * rng.random(PETALS) / PETALS,
        "high": 1.5 + 3.2 * rng.random(PETALS), "pace": 0.75 + 0.5 * rng.random(PETALS),
        "spin": rng.random(PETALS) * 6.28, "warm": rng.random(PETALS),
        "words": [], "night": 0.0, "low": 0.0, "beats": 0.0, "blade": 0.75, "swing": 0.0, "sweep": 0.0, "aim": 0.0,
        "glint": 9.0, "pile": 0.0, "morning": 0.0, "was": 0, "broke": 99.0, "finished": 0, "blown": False,
        "judged": True, "true": False,
    }


def around(q):
    """A place on the ring through the middle of the truss, 0 to 4."""
    q = q % 4
    k, r = q.astype(int), (q % 1) * 2.3 - 1.15
    px = np.choose(k, [np.full_like(r, 1.15), -r, np.full_like(r, -1.15), r])
    pz = np.choose(k, [r, np.full_like(r, 1.15), -r, np.full_like(r, -1.15)])
    return px, pz


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["voice"]
    s = st["score"].follow(f, h)
    ear, y, u = s.ear, st["y"], st["u"]
    if f.discontinuity:
        st["words"].clear()
        st.update(night=0.0, beats=0.0, blade=0.75, pile=0.0, morning=0.0, was=0, broke=99.0, finished=0, blown=False, judged=True, true=False)
    step = 0.0 if f.freeze else f.dt / s.span
    way = -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    ease = lambda beats: 1 - np.exp(-step / beats)
    st["beats"] += step
    st["broke"] += step

    # Morning comes with a drop. Heavy going for long enough counts too, if none was heard.
    # It's a false dawn, and dusk again, unless the song now weighs as much as it ever has.
    if s.drop:
        st["blown"], st["judged"], st["true"] = st["finished"] > 0, False, True
    if not st["judged"] and s.since > 16:
        st["judged"], st["true"] = True, ear._slow > 0.9 * ear._full
        st["finished"] += st["true"]
    if s.opened > 260 and not st["finished"]:
        st["true"] = True
    day = st["true"] and (s.drive > 0.35 or s.since < 16)
    st["morning"] += (day - st["morning"]) * (ease(0.05) if s.drop else ease(1.5))
    if s.drop:
        st["broke"], st["pile"], st["was"] = 0.0, 0.0, 0
        st["high"] = 1.25 - 0.55 * (np.arange(PETALS) % 3) - 0.3 * st["warm"]
    day = st["morning"]
    dark = 1 - day

    # --- the blade ---------------------------------------------------------------
    falling = s.calm > 3
    if not falling:
        st["night"] = (st["night"] + step) % NIGHT
        st["low"] = 0.0
        bar = np.floor(st["night"] / 4)
        goal = 0.78 - 1.62 * bar / 13 if bar < 14 else 0.78
    else:
        st["low"] += step
        goal = 0.5 - 1.45 * min(1.0, st["low"] / 26)
        st["night"] = 0.0
    if s.since < 3:
        goal = 0.78
    st["blade"] += (goal - st["blade"]) * ease(0.12 if s.since < 3 else 0.35)
    st["swing"] = 0.13 * np.sin(st["beats"] * np.pi / 8)
    shiver = 0.012 * ear.thump * np.sin(40 * f.t)
    height = st["blade"] + shiver + 0.17 * u * u + st["swing"] * u
    d = y - height
    under = d < 0
    thick = 0.78 * (1 - np.square(u / 2.15))
    body = (d > 0) & (d < thick)
    keen = np.clip(1.5 - np.abs(d - 0.07) / 0.07, 0, 1)
    if ear.snap:
        st["glint"] = -2.0
    st["glint"] += 4.5 * step
    shine = body * np.clip(1.6 - np.abs(u + 0.5 * d - st["glint"]) / 0.16, 0, 1)
    here = alive * max(dark, float(np.clip(1.2 - st["broke"], 0, 1)))
    if here > 0.01:
        rgb += c["steel"] * (body * (0.42 + 0.22 * ear.thump) * here)[:, None]
        rgb += c["edge"] * ((keen * (1.0 + 0.25 * ear.thump) + 0.7 * shine) * here)[:, None]
        rgb += c["steel"] * (st["thread"] * (d > thick) * 0.45 * here)[:, None]
    # The thin line of dawn, drawn round the floor from the lamp, which sends the blade back up
    dawn = np.clip((st["night"] - 50) / 6, 0, 1) * dark * (not falling)
    if dawn > 0:
        far = (2.6 - st["x"] - st["z"]) / 5.2
        rgb += c["apricot"] * ((y < -1.25) * (far < dawn * 1.05) * alive * np.clip((NIGHT - st["night"]) / 2, 0, 1))[:, None]

    # --- morning -----------------------------------------------------------------
    tale = s.scene % 3 if s.since > 1 else 0
    if tale != st["was"]:
        st["was"], st["pile"] = tale, 0.0  # a gust clears the floor for the next one
    if day > 0.02:
        blown = st["blown"]
        fall = (0.7 * np.exp(-s.since / 3) + 0.16 + 0.42 * ear.rumble + 0.25 * ear.thump) * step * way
        st["high"] = st["high"] - fall * st["pace"] * (0.35 if blown else 1)
        gone = st["high"] < -1.6
        st["high"] = np.where(gone, st["high"] + 3.3, st["high"])
        st["pile"] = min(0.6, st["pile"] + 0.02 * step)
        if blown:
            st["side"] = (st["side"] + 0.16 * step * way * st["pace"]) % 4
        st["spin"] = st["spin"] + step * way * 0.35 * st["pace"]
        many = PETALS if tale == 0 else 5
        px, pz = around(st["side"][:many] + 0.10 * np.sin(st["spin"][:many]))
        py, turn = st["high"][:many], 0.9 * np.sin(st["spin"][:many])
        cu, cv = (px - pz) * R2, (px + pz) * R2
        petal = np.zeros((2, len(y)), np.float32)
        for i in range(many):  # only the lights near each one
            du = u - np.float32(cu[i])
            near = np.flatnonzero(np.abs(du) < 0.56)
            du, dy, dv = du[near], y[near] - np.float32(py[i]), st["v"][near] - np.float32(cv[i])
            co, si = np.float32(np.cos(turn[i])), np.float32(np.sin(turn[i]))
            size = np.square((du * co + dy * si) / 0.52) + np.square((dy * co - du * si) / 0.24) + np.square(dv / 0.45)
            k = int(st["warm"][i] > 0.55)
            petal[k, near] = np.maximum(petal[k, near], np.clip((1.15 - size) * 5, 0, 1))
        glow = (0.95 + 0.35 * ear.thump) * day * alive
        rgb += c["apricot"] * (petal[1] * glow)[:, None]
        rgb += c["rose"] * (petal[0] * glow)[:, None]
        heap = st["floor"] * (y < -1.0) * (st["turn"] < st["pile"]) * day * alive
        rgb += (c["wine"] + (c["rose"] - c["wine"]) * (st["tint"] > 0.7)[:, None]) * (heap * 0.6)[:, None]
        # First light: one flat sheet comes up through the frame as the blade breaks
        if st["broke"] < 7:
            rise = -1.45 + 2.9 * st["broke"] / 6
            rgb += c["apricot"] * ((np.abs(y - rise) < 0.2) * 1.2 * day)[:, None]
        if tale == 1:  # the scimitar in the story: a curved sheet that swings round on each snare
            st["aim"] += 0.7854 * ear.snap * way
            st["sweep"] += (st["aim"] - st["sweep"]) * ease(0.22)
            co, si = np.cos(st["sweep"]), np.sin(st["sweep"])
            sheet = st["x"] * co + st["z"] * si - 0.55 + 0.42 * y * y
            on = np.clip(1.5 - np.abs(sheet) / 0.09, 0, 1) * ((st["z"] * co - st["x"] * si) > -0.3)
            rgb += c["edge"] * (on * 0.9 * day * alive)[:, None]

    # --- the lamp and what it says ---------------------------------------------------
    if h.note or (day > 0.5 and tale == 2 and ear.beat):
        st["words"] = st["words"][-13:] + [[0.0, 0.10 + 0.16 * h.pitch]]
    for w in st["words"]:
        w[0] += step * 0.95
    st["words"] = [w for w in st["words"] if w[0] < 5.4]
    talk = max(h.level, 0.35)
    rgb *= (1 - 0.35 * h.shine)
    if st["words"]:
        said = np.zeros_like(y)
        for at, long in st["words"]:
            np.maximum(said, (np.abs(st["walk"] - at) < long) * (1 - 0.11 * at), out=said)
        said *= np.where(under, 1.0, day)  # the steel cuts a sentence short
        rgb += c["rose"] * (said * alive * (0.95 if tale == 2 else 0.75 * dark))[:, None]
    bulb = np.clip((0.24 + 0.16 * talk - st["lamp"]) * 14, 0, 1)
    tongue = st["flame"] * (y < -1.05 + 0.75 * h.level * (0.85 + 0.15 * np.sin(23 * f.t))) * under
    rgb += c["rose"] * ((bulb * (0.45 + 0.6 * talk) + 0.55 * tongue) * alive)[:, None]
    rgb += c["edge"] * (bulb * h.level * 0.35 * alive)[:, None]
