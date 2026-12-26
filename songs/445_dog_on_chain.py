"""A guard dog on a chain. A low amber muzzle rumbles at one corner, and a cold steel chain runs
back over the frame to a peg on the far top corner. Every growl of the bass is a lunge: the dog
slides out along the floor, the teeth show as a jagged white row, and the chain snaps taut.

The drop breaks a link. The chain flies apart, the frame is raw red meat, and the jaws bite it away
chunk by chunk on the beat until only two eyes are left in the dark. Then you're standing in the
mouth: fangs come down and up the posts on each growl and shut on the snare. Then the whole pack
arrives, a muzzle at each floor corner, snapping in turn, before it goes back to eating.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, Walkers

API = 1
SONG = {"title": "Bassline Growler", "artist": "Ed Solo/MC Melo D NSS", "bpm": 175, "seconds": 187}
SWATCHES = {"amber": "#ff7a00", "bone": "#fff6e4", "steel": "#7fb4ff", "meat": "#c8001c", "eye": "#ffc400"}
BITES = 24


def setup(cube):
    g = Place(cube)
    xyz = np.array(cube.xyz, np.float32)
    corner = np.asarray(cube.corner_xyz)
    odd = (g.run % 3) / 2.0
    # Where along its own edge each light is, in metres
    axis = np.abs(np.stack((g.x, g.y, g.z), 1)).argmin(axis=1)
    along = xyz[np.arange(cube.n), axis]
    # The meal: two mouthfuls an edge, following the edges round. Each light knows which one takes it.
    order, spots = np.argsort([0, 6, 3, 9, 1, 7, 4, 10, 2, 8, 5, 11]), []
    taken, reach = np.full(cube.n, 99), 0.70 + 0.16 * (odd - 0.5) + 0.05 * np.sin(along * 40)
    for e in order:
        me = g.edge == e
        ax = int(np.bincount(axis[me]).argmax())
        sign = np.sign(np.median(xyz[me], axis=0))
        for half in (-0.65, 0.65):
            spot = 1.2 * sign
            spot[ax] = half
            eats = (np.linalg.norm(xyz - spot, axis=1) < reach) & (taken == 99)
            taken[eats] = len(spots)
            spots.append((spot, ax, me))
    rest = taken == 99  # scraps go to whoever is nearest
    taken[rest] = np.linalg.norm(xyz[rest, None] - np.array([v[0] for v in spots])[None], axis=2).argmin(axis=1)
    # The chain: from the peg down to the kennel, then along the floor to where the dog can get to
    at = 2
    chain = np.full(cube.n, -1.0)
    for i, d in enumerate((2, 1, 4)):
        idx, far = cube.route(at, at ^ d)
        chain[idx] = np.where(chain[idx] < 0, i + far, chain[idx])
        at ^= d
    away = [np.linalg.norm(xyz - c, axis=1) for c in corner]
    feet = np.flatnonzero(corner[:, 1] < 0)[[0, 1, 3, 2]]
    return {"hero": Hero("bass"), "score": Score(), "at": g, "xyz": xyz, "odd": odd, "along": along,
            "taken": taken, "spots": spots, "chain": chain, "away": away, "feet": feet,
            "bits": Walkers(cube, 12), "lunge": 0.0, "taut": 0.0, "bump": 0.0, "snap": 9.0, "eaten": 0,
            "bite": 9.0, "growl": 0.0, "clock": 0.0, "jaw": 0.0, "turn": 0, "bark": np.zeros(4), "rest": 9.0}


def render(f, rgb):
    st, c, g = f.state, f.colour, f.state["at"]
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    db = 0.0 if f.freeze else dt / s.span
    if f.discontinuity:
        st.update(snap=9.0, bite=9.0, eaten=0, lunge=0.0, taut=0.0)
    alive = min(1.0, 3 * f.energy)
    xyz, odd, along = st["xyz"], st["odd"], st["along"]
    st["clock"] += db
    st["bump"] = 1.0 if ear.beat else st["bump"] * np.exp(-db / 0.4)
    st["growl"] += (h.level - st["growl"]) * (1 - np.exp(-db / 0.12))
    growl = st["growl"]
    storm = s.storm
    loose = storm > 0.5 and s.drops > 0
    scene = s.scene % 4 if loose else -1
    st["snap"] += db
    st["bite"] += db
    if s.drop:
        st["snap"], st["eaten"], st["bite"] = 0.0, 0, 9.0
        st["bits"].start[:] = 5  # they all fly from the broken link
        st["bits"].along[:] = 0.02
    if ear.beat and loose and int(s.since) % 32 < 1:
        st["eaten"] = 0
    # Ridges that shake with the growl, so amber is never a flat glow
    ridge = 0.35 + 0.65 * (np.sin(along * 34 + st["clock"] * 9 + 3 * odd) > 0.1 - 0.7 * growl)
    teeth = ((along * 6.5 + 0.5 * (odd > 0.4)) % 1.0 < 0.52)

    # --- chained up ------------------------------------------------------------------------
    if not loose:
        st["rest"] += db
        if h.note and st["rest"] > 1.8:
            st["lunge"], st["rest"] = 1.0, 0.0
        st["lunge"] *= np.exp(-db / 0.7)
        out = 1 - (1 - st["lunge"]) ** 2
        st["taut"] = max(st["taut"] * np.exp(-db / 0.3), out if out > 0.9 else 0.0)
        place = 2.25 + 0.75 * out  # how far along the chain's path the dog has got
        link = st["chain"]
        # Long links and gaps. Slack, they creep and shiver; taut, they lock and go white
        shiver = 0.25 * (1 - st["taut"]) * np.sin(st["clock"] * 14 + link * 5) * ear.crack
        links = (link * 9 + shiver + 0.5 * (odd > 0.4)) % 1.0 < 0.60
        shown = 2.0 - min(2, s.opened // 32)  # more of it comes out of the dark each eight bars
        here = (link >= shown) * (link < place - 0.12)
        steel = c["steel"] * (0.20 + 0.30 * ear.crack) + c["bone"] * (0.75 * st["taut"])
        rgb += steel * (here * links * (0.55 + 0.45 * alive) * s.light)[:, None]
        peg = (st["away"][2] < 0.38) * (s.opened >= 64)
        rgb += c["steel"] * (peg * (0.35 + 0.5 * st["bump"] * s.drive) * alive * s.light)[:, None]
        a, b = np.asarray(f.cube.corner_xyz[1]), np.asarray(f.cube.corner_xyz[5])
        nose = a + (b - a) * (place - 2)
        far = np.linalg.norm(xyz - nose, axis=1)
        size = 0.34 + 0.34 * growl + 0.12 * out
        muzzle = far < size + 0.06 * odd
        dim = alive * s.hero_light
        rgb *= (1 - 0.9 * muzzle * dim)[:, None]
        rgb += c["amber"] * (muzzle * ridge * (0.35 + 0.8 * growl) * dim)[:, None]
        gums = (far > size - 0.04) * (far < size + 0.24) * teeth
        rgb += c["bone"] * (gums * max(out, 0.15) * (0.2 + 1.1 * out) * dim)[:, None]
        return

    # --- the link breaks -------------------------------------------------------------------
    snap = st["snap"]
    if snap < 12:
        st["bits"].move(db * (0.30 + 1.1 * np.exp(-snap / 2.0)) * (0.7 + 0.05 * np.arange(12)))
        bits = st["bits"].light(0.22).max(axis=1)
        rgb += (c["steel"] * 0.6 + c["bone"] * 0.7) * (bits * (1 - snap / 12))[:, None]
        burst = np.abs(st["away"][5] - 1.9 * snap)
        rgb += c["bone"] * ((burst < 0.30) * teeth * np.exp(-snap / 1.2) * 1.3)[:, None]

    # --- eating the frame --------------------------------------------------------------------
    if scene in (0, 3):
        if ear.beat and snap > 0.5 and st["eaten"] < BITES:
            st["eaten"], st["bite"] = st["eaten"] + 1, 0.0
        n = st["eaten"]
        left = (st["taken"] >= n) & (odd < 0.9)
        fibre = 0.22 + 0.78 * (np.sin(along * 21 + 5 * g.lane) > 0.1)
        rgb += c["meat"] * (left * fibre * (0.30 + 0.35 * growl + 0.15 * st["bump"]))[:, None]
        if n and st["bite"] < 1.2:
            spot, ax, me = st["spots"][n - 1]
            t = st["bite"]
            off = np.abs(along - spot[ax]) * me + 9.0 * ~me
            shut = 0.55 * max(0.0, 1 - t / 0.30) ** 0.6  # the two rows slam together
            row = (off > shut - 0.10 * odd) * (off < shut + 0.34 + 0.12 * odd)
            power = np.exp(-max(0.0, t - 0.35) / 0.3)
            rgb *= (1 - row * power)[:, None]
            rgb += c["bone"] * (row * power * 1.3)[:, None]
            rgb += c["amber"] * ((off > shut + 0.38) * (off < shut + 0.85) * ridge * power * 1.1)[:, None]
        if n >= BITES:  # nothing left but the eyes, high on two neighbouring posts
            look = 0.45 + 0.16 * np.sin(st["clock"] * np.pi / 4)
            for i in (1, 2):
                way = st["away"][st["feet"][i]]
                post = g.post & (way < 2.6) & (np.hypot(xyz[:, 0] - f.cube.corner_xyz[st["feet"][i], 0],
                                                         xyz[:, 2] - f.cube.corner_xyz[st["feet"][i], 2]) < 0.45)
                lid = 0.30 * (0.35 + 0.65 * growl)
                rgb += c["eye"] * (post * (np.abs(xyz[:, 1] - look) < lid) * 1.3)[:, None]

    # --- standing in the mouth ----------------------------------------------------------------
    elif scene == 1:
        if h.note:
            st["jaw"] = max(st["jaw"], 0.55)
        if ear.snap:
            st["jaw"] = 1.0
        st["jaw"] *= np.exp(-db / 0.9)
        j = 0.22 + 0.78 * st["jaw"]
        fang = np.abs(xyz[:, 1])  # 1.3 at the gums, 0 where they meet
        tip = 1.28 * (1 - j) + 0.22 * odd
        bite = g.post & (fang > tip)
        rgb += c["bone"] * (bite * (0.45 + 0.8 * st["jaw"]))[:, None]
        gum = ~g.post & ~g.corner
        rgb += c["meat"] * (gum * (odd > 0.4) * ridge * (0.12 + 0.6 * growl))[:, None]
        small = gum * teeth * (odd < 0.4)
        rgb += c["bone"] * (small * (0.10 + 0.75 * st["jaw"]))[:, None]
        rgb += c["amber"] * (g.corner * (0.25 + 0.7 * growl) * ridge)[:, None]

    # --- the pack ----------------------------------------------------------------------------
    else:
        st["bark"] *= np.exp(-db / 1.0)
        if h.note or ear.snap:
            st["turn"] = (st["turn"] + (1 if ear.snap else 2)) % 4
            st["bark"][st["turn"]] = 1.0
        for i in range(4):
            b = st["bark"][i]
            far = st["away"][st["feet"][i]]
            size = 0.36 + 0.75 * (1 - (1 - b) ** 2) + 0.10 * growl
            rgb += c["amber"] * ((far < size) * ridge * (0.18 + 0.95 * b))[:, None]
            rgb += c["bone"] * ((far > size) * (far < size + 0.30) * teeth * 1.3 * b)[:, None]
        # and each has a length of broken chain dragging overhead
        drag = (g.around * 24 + st["clock"] * 0.75) % 6.0
        rgb += c["steel"] * ((g.up > 0.85) * ~g.post * (drag < 3) * (drag % 1.0 < 0.55) * (0.35 + 0.6 * ear.crack))[:, None]
