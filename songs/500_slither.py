"""A python that has swallowed a lamp. Its body is one thin olive tube wound through all eight corners of the frame, and
in the dark you only see it where the fat mint-green lump is squeezing along inside: thin skin, swelling to the full
width of the truss, thin again. It moves the way a snake swallows, a shove on each beat, and the growling bass fattens it.
At the drop the lump splits. The halves race opposite ways and pass through each other every eight beats on the far side
of the cube, and every bend they push through stays bruised violet for a moment. Later the halves split again. In the
While the drums play the whole snake works: each kick squeezes two more gulps out from the middle of the front, along
the floor and the roof, the bass puffs its scales up to the full width of the truss, and each snare is a strike: a red
tongue stabs down one front post and forks, with a violet flash in the bends beside it. In the
breakdown it lies digesting in one low corner, while up above two yellow eyes blink and a red forked tongue flicks out.
"""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Slither", "artist": "Bensley", "bpm": 174.0, "seconds": 297}
SWATCHES = {"skin": "#567d06", "lamp": "#12f58e", "core": "#e6ffe0", "bruise": "#7a18ff", "tongue": "#ff1436", "eye": "#ffe000"}

COIL = (0, 1, 5, 4, 6, 7, 3, 2)  # the way the snake is wound, back to where it began
BELLY = 2.0  # where it digests: corner 5, low at the front


def setup(cube):
    pos = np.full(cube.n, 99.0, np.float32)
    for k, a in enumerate(COIL):
        i, p = cube.route(a, COIL[(k + 1) % 8])
        plain = ~np.asarray(cube.corners)[i]
        pos[i[plain]] = k + p[plain]
    for k, a in enumerate(COIL):  # one place along the snake for each light in a bend
        corner = np.asarray(cube.corner[a])
        out, back = np.zeros(cube.n), np.zeros(cube.n)
        i, p = cube.route(a, COIL[(k + 1) % 8])
        out[i] = p
        i, p = cube.route(a, COIL[k - 1])
        back[i] = p
        pos[corner] = (k + out[corner] - back[corner]) % 8
    on = np.flatnonzero(pos < 50)
    # How deep each light is, from the outer line of its edge to the inside of the truss
    q = 1.35 - np.sort(np.abs(cube.xyz), axis=1)
    deep = np.hypot(q[:, 1], q[:, 2]).astype(np.float32)
    bend = np.full(cube.n, -1)
    for k, a in enumerate(COIL):
        bend[np.asarray(cube.corner[a])] = k
    bends = np.flatnonzero(bend >= 0)
    # The posts the snake isn't wound round belong to the tongue. Both front ones, and two beams behind
    stabs = []
    for a, b in ((7, 5), (3, 1), (6, 2), (0, 4)):
        i, p = cube.route(a, b)
        stabs.append((i, p.astype(np.float32), deep[i], (p * 7 + deep[i] * 4).astype(np.float32)))
    here = pos[on]
    mid = np.minimum(np.abs((here - 1.5 + 4) % 8 - 4), np.abs((here - 5.5 + 4) % 8 - 4)).astype(np.float32)
    lozenge = np.abs((here * 8) % 1 - 0.5) * 2
    fork = [cube.route(7, 3), cube.route(7, 6)]
    fork = [(i[deep[i] < 0.12], p[deep[i] < 0.12]) for i, p in fork]
    eyes = np.flatnonzero(np.minimum(*(np.linalg.norm(cube.xyz - np.array(e), axis=1)
                                       for e in ((0.8, 1.3, 1.3), (1.3, 1.3, 0.8)))) < 0.17)
    return {
        "hero": Hero("bass"), "score": Score(), "on": on, "pos": pos[on], "deep": deep[on],
        "scale": ((pos[on] * 18) % 1 < 0.62).astype(np.float32), "bends": bends, "bend": bend[bends], "bruise": np.zeros(8, np.float32),
        "fork": fork, "eyes": eyes, "u": 0.0, "home": BELLY, "run": 0.0, "fat": 0.4, "rest": 0.0, "flick": 0.0, "meet": 0.0,
        "split": 0.0, "blink": 0.0, "coil": 0.0, "stabs": stabs, "mid": mid, "plain": bend[on] < 0, "lozenge": lozenge.astype(np.float32),
        "gulps": [], "strikes": [], "hand": 0, "bass": 0.0, "work": 0.0, "slide": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = dt / s.span
    awake = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["bruise"][:] = 0
        st.update(split=0.0, run=0.0, rest=0.0, gulps=[], strikes=[])
    storming = s.storm > 0.5 and s.drops > 0
    resting = s.calm > 4 and s.since > 8

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    ease("rest", float(resting), 3, 0.5)
    ease("coil", float(storming), 0.2, 6)
    ease("fat", 0.35 + 0.65 * h.level, 0.12, 0.6)
    ease("meet", 0.0, 0.7)
    ease("flick", 0.0, 0.45)

    # --- where the lumps are ---
    if s.drop:
        st.update(home=st["u"], run=0.0, split=1.0, meet=1.0)
    shove = 0.3 + 1.9 * np.exp(-3.2 * (f.audio.beat % 1.0))  # averages about 0.9 over a beat
    if storming and st["split"]:
        before = st["run"]
        st["run"] += beats * 0.5 * shove / 0.87
        if int(before / 4) != int(st["run"] / 4):
            st["meet"] = 1.0
        lumps = [st["home"] + st["run"], st["home"] - st["run"]]
        if (s.scene + s.drops) % 2 == 0:  # split again
            lumps += [lumps[0] + 4, lumps[1] + 4]
        st["u"] = lumps[0] % 8
    else:
        st["split"] = 0.0
        pull = ((BELLY - st["u"] + 4) % 8 - 4) if resting else 0.0
        step = np.clip(pull, -0.3, 0.3) if resting else 0.22 * shove
        st["u"] = (st["u"] + beats * step * awake) % 8
        lumps = [st["u"]]

    # --- skin: a thin line that swells round each lump ---
    pos, deep = st["pos"], st["deep"]
    long = 0.44 + 0.10 * st["fat"] + 0.22 * st["meet"] - 0.06 * (len(lumps) > 2)
    near = np.full(len(pos), 9.0, np.float32)
    for u in lumps:
        near = np.minimum(near, np.abs((pos - u + 4) % 8 - 4))
    swell = np.clip(1 - np.square(near / long), 0, 1)
    breath = 0.8 + 0.2 * np.sin(f.t * 0.9) if st["rest"] > 0.01 else 1.0
    width = 0.09 + 0.56 * swell * (0.45 + 0.55 * st["fat"]) * (1 - 0.45 * st["rest"])
    body = np.clip((width - deep) / 0.02, 0, 1)
    line = body * (near >= long)
    skin = line * st["scale"] * (np.exp(-np.maximum(near - long, 0) / 0.35) * 0.8 + 0.42 * st["coil"] * ((pos * 1.5 - st["slide"]) % 1.0 < 0.55))
    rgb[st["on"]] += (skin * awake)[:, None] * c["skin"]

    # --- the whole snake at work, as strong as the drums ---
    ear = s.ear
    ease("work", s.drive * (1.0 if storming else 0.55 + 0.25 * min(1.0, s.opened / 48)), 0.1 if s.drop else 1.0)
    # loud but with the bass taken out: it still squirms, on the voices and the beat
    squirm = 0.45 * float(np.clip((f.energy - 0.2) / 0.2, 0, 1))
    go = max(float(st["work"]) * awake, squirm)
    push = max(ear.rumble, 0.9 * ear.voice if s.drive < 0.4 else 0.0)
    st["bass"] += (push - st["bass"]) * (1 - np.exp(-dt / (0.03 if push > st["bass"] else 0.12)))
    st["slide"] += beats * 0.5
    st["gulps"] = [v + beats for v in st["gulps"] if v < 1.6]
    st["strikes"] = [[k, v + beats] for k, v in st["strikes"] if v < 1.2]
    if go > 0.06:
        if ear.kick and (not st["gulps"] or st["gulps"][-1] > 0.7):
            st["gulps"].append(0.0)
        elif ear.beat and s.drive < 0.4 and not st["gulps"]:
            st["gulps"].append(0.0)
        if ear.snap and (not st["strikes"] or st["strikes"][-1][1] > 0.7):
            st["hand"] ^= 1
            st["strikes"].append([st["hand"], 0.0])
            for k in ((1, 6), (2, 5))[st["hand"]]:  # the bends at the front, crosswise
                st["bruise"][k] = max(st["bruise"][k], 0.8 * go)
        # scales: lozenges that puff out from the thin skin to the whole width of the truss
        puff = 0.10 + 0.52 * st["bass"] * min(1.0, 0.35 + go)
        scales = np.flatnonzero((deep < puff * (1 - 1.4 * st["lozenge"])) & (near >= long) & st["plain"] & ((pos * 1.5 - st["slide"]) % 1.0 < 0.50))
        rgb[st["on"][scales]] += c["skin"] * (0.65 + 0.75 * st["bass"])
        for v in st["gulps"]:
            behind = 2.3 * (1 - np.exp(-v / 0.7)) - st["mid"]
            gulp = np.clip(behind * 12, 0, 1) * np.clip(1 - behind / (0.30 + 0.32 * go), 0, 1) * (deep < 0.16 + 0.5 * go * min(1.0, 1.6 - 0.6 * v))
            seen = np.flatnonzero(gulp > 0.02)
            rgb[st["on"][seen]] += c["lamp"] * (gulp[seen] * min(1.0, 1.6 - v) * 0.85 * min(1.0, 1.3 * go))[:, None]
        for k, (i, p, thick, lace) in enumerate(st["stabs"]):
            # the bruise coils up them with the bass, and the tongue goes through it
            held = np.flatnonzero(((lace - st["slide"]) % 1.0 < 0.30) & (p > 1 - 1.05 * st["bass"] * min(1.0, 0.4 + go)))
            rgb[i[held]] += c["bruise"] * (0.75 * min(1.0, 1.3 * go))
        for hand, v in st["strikes"]:
            for k in (hand, 2 + hand):
                i, p, thick, _ = st["stabs"][k]
                tip = 1.05 * min(1.0, v / 0.16) * min(1.0, max(0.0, 1.2 - v) / 0.4)
                tongue = (p < tip) & np.where(p > 0.55, thick > 0.20, thick < 0.45)
                rgb[i[tongue]] = c["tongue"] * min(1.0, 1.3 * go) + c["core"] * 0.25 * (v < 0.25)

    # --- bends stay bruised where something was pushed through ---
    st["bruise"] *= np.exp(-beats / 0.8)
    for u in lumps:
        gap = abs(u - round(u))
        if gap < 0.2 and not resting:
            k = int(round(u)) % 8
            st["bruise"][k] = max(st["bruise"][k], 1.0 if storming else 0.55)
    hurt = st["bruise"][st["bend"]] * 0.95 * awake
    rgb[st["bends"]] += hurt[:, None] * c["bruise"]
    rgb *= s.light

    # --- eyes and tongue, only while it digests ---
    if st["rest"] > 0.05:
        st["blink"] = (st["blink"] + beats / 16) % 1.0
        rgb[st["eyes"]] = (st["rest"] * (0.0 if st["blink"] > 0.95 else 0.9) * s.hero_light) * c["eye"]
        if s.ear.snap or s.ear.kick:
            st["flick"] = 1.0
        for i, p in st["fork"]:
            tip = 0.25 + 0.5 * st["flick"]
            lit = ((p > 0.24) & (p < tip) & (st["flick"] > 0.08)) * st["rest"] * s.hero_light
            rgb[i] = np.maximum(rgb[i], lit[:, None] * c["tongue"])

    # --- the lump itself, last: mint, white-hot in the middle when the bass growls ---
    inside = body * (near < long)
    light = inside * (0.35 + 0.65 * swell) * (0.55 + 0.45 * st["fat"]) * breath * (1 - 0.6 * st["rest"])
    hot = np.clip(swell * 2.2 - 1.75 + 0.25 * h.level + 0.25 * st["meet"], 0, 0.85)[:, None] * (1 - st["rest"])
    tint = c["lamp"] + (c["core"] - c["lamp"]) * hot
    i, keep = st["on"], inside > 0
    rgb[i[keep]] = (light[keep] * awake * s.hero_light)[:, None] * tint[keep]
