"""A dead telegraph line in the desert. Slack grey wires sag between the top corners, each corner a squat knob of aqua
glass, with nothing under them but a tan floor. The hum lights one knob and sends one lonely dot along the wire, which
dies before anybody answers, and the heavy verses only throw sand up the posts. The drop is a message at last: the wires
whip taut, the glass flares sea green with bent sunlight inside, and OUT HERE goes over the front in real Morse, dots
and dashes as thick as the truss, running to earth down the posts. Notes of the lead burn white as they pass. Then the
reply comes from the other end and the two cross, and in the second drop the plucked wires ring in standing waves."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Out Here", "artist": "Tsuruda", "bpm": 172.0, "seconds": 159}
SWATCHES = {"wire": "#8794a8", "glass": "#0fcf9e", "deep": "#067a80", "sand": "#c4783a", "sun": "#ffc23c",
            "white": "#e6fff2"}
MORSE = " ".join({"O": "---", "U": "..-", "T": "-", "H": "....", "E": ".", "R": ".-."}[x] for x in "OUTHERE")
FINE = 16           # history kept per beat
KEEP = 160          # ten beats of it
PACE = 0.85         # edges a beat along the wire


def setup(cube):
    keys = []
    for mark in MORSE:                      # a dot is one unit, a dash three, a letter gap three in all
        keys += {".": [1, 0], "-": [1, 1, 1, 0], " ": [0, 0]}[mark]
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    block = (np.abs(x) > 0.74) & (np.abs(y) > 0.74) & (np.abs(z) > 0.74)
    wire = (y > 0.7) & ~block
    face = np.abs(z) > 0.7
    # Distance along the line in edges, 1 at the front left knob and 2 at the front right
    d = np.where(face, np.where(z > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2), np.where(x < 0, (z + 1) / 2, 2 + (1 - z) / 2))
    post = (np.abs(x) > 0.7) & face & (np.abs(y) < 0.74)
    knob = np.where(z > 0, 1 + (x > 0), np.where(x > 0, 3, 0))
    d = np.where(post, knob + (1 - y) / 2, d)
    # The same from the other end, for the reply
    other = np.where(post, np.where(z > 0, 2 - (x > 0), 3) + (1 - y) / 2, np.where(face & (z > 0), 3 - d, 4 - d))
    u = np.where(face, x, z)
    high = y > 0.86
    return {"score": Score(), "hero": Hero("lead", 280, 950), "at": g, "keys": np.array(keys + [0, 0], float),
            "d": d, "other": np.clip(other, 0, 5), "u": u, "wire": wire, "high": high, "post": post, "block": block,
            "glass": block & (y > 0), "foot": (y < -0.7), "knob": knob, "front": z > 0.7,
            "face": np.where(z > 0.7, 1.0, 0.5), "dust": np.where(z > 0.7, 1.0, 0.28), "far": z < -0.7, "ray": 2.2 * x + 3.1 * y + 1.3 * z,
            "sent": np.zeros(KEEP), "hot": np.zeros(KEEP), "clock": 0.0, "tick": 0, "lamp": np.zeros(4), "turn": 1,
            "kick": 0.0, "snap": 0.0, "taut": 0.0, "bend": 0.0, "sway": 0.0, "gust": 0.0, "mode": 4}


def render(f, rgb):
    st, c = f.state, f.colour
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["sent"][:], st["hot"][:], st["taut"] = 0, 0, 0.0
    alive = min(1.0, 3 * f.energy)
    power = max(s.storm, 0.9 * s.drive)
    hold = float(np.clip((s.togo - 11) / 6, 0, 1)) if s.togo < 90 else 1.0
    st["kick"] = 1.0 if ear.beat else st["kick"] * np.exp(-beats / 0.5)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.5)
    kick, snap = st["kick"], st["snap"]
    talking = s.storm > (0.5 if st["taut"] > 0.5 else 0.68)
    st["taut"] += (talking - st["taut"]) * (1 - np.exp(-beats / (0.08 if talking else 2.0)))
    taut = st["taut"]

    # --- the key. A sixteenth of a beat at a time: Morse in the drop, one short dot for each hum before it
    keys = st["keys"]
    if s.drop:                                              # the line is full the moment it lands
        back = (st["tick"] - np.arange(KEEP)) // 4 % len(keys)
        st["sent"][:], st["hot"][:] = keys[back], 0
    st["clock"] += beats * FINE
    steps = min(int(st["clock"]), 32)
    st["clock"] -= int(st["clock"])
    if steps:
        new = (st["tick"] + np.arange(steps, 0, -1))
        st["tick"] += steps
        for name in ("sent", "hot"):
            st[name][steps:] = st[name][:-steps].copy()
        st["sent"][:steps] = keys[new // 4 % len(keys)] if talking else h.since < 0.35 * s.span or kick * power > 0.5
        st["hot"][:steps] = h.on
    if h.note or ear.beat and power > 0.6:
        st["turn"] = (st["turn"] + 1) % 4 if talking or power > 0.6 else 3 - st["turn"] if st["turn"] in (1, 2) else 1
        st["lamp"][st["turn"]] = 1.0
        if talking:
            st["lamp"][3 - st["turn"]] = 1.0
    st["lamp"] *= np.exp(-beats / (0.7 if talking else 1.6))

    wire, high, face, front = st["wire"], st["high"], st["face"], st["front"]
    rest = 0.3 + 0.7 * hold

    # --- slack wire: high at the glass, down to the lower chord in the middle, swinging a little
    if taut < 0.98:
        st["sway"] += beats * (0.25 + 0.6 * power)
        dip = 0.50 + 0.10 * np.sin(st["sway"]) + 0.10 * kick * power
        slack = wire & np.where(high, np.abs(st["u"]) > dip, np.abs(st["u"]) < dip + 0.12)
        rgb += c["wire"] * (slack * face * (1 - taut) * alive * rest * (0.26 + 0.35 * kick * power))[:, None]
        # The dot, dying as it goes
        far = np.maximum(st["d"] - 1, 0)
        late = (far * 1.0 * FINE / 0.6).astype(int).clip(0, KEEP - 1)
        dot = st["sent"][late] * np.clip(1.5 - 0.75 * far, 0, 1) * (st["d"] >= 1) * slack
        rgb += c["glass"] * (dot * (1 - taut) * alive * (0.35 + 0.65 * hold) * 0.85)[:, None]

    # --- the floor, and the sand the drums throw up from it
    st["gust"] += beats * (0.15 + 0.6 * power)
    ripple = (st["u"] * 1.6 + 0.5 * g.y + st["gust"]) % 1.0 < 0.42 + 0.2 * ear.rumble
    ground = st["foot"] & ripple
    rgb += c["sand"] * (ground * st["dust"] * alive * rest * (0.30 + 0.45 * ear.rumble * power))[:, None]
    tall = -0.75 + power * (1.6 * ear.rumble * (0.35 + 0.65 * kick)) * (1 - 0.6 * taut) * (0.55 + 0.75 * g.lane)
    plume = st["post"] & (g.y < tall)
    rgb += c["sand"] * (plume * st["dust"] * alive * rest * (0.75 - 0.25 * taut))[:, None]
    puff = st["foot"] & (np.abs(np.abs(st["u"]) - 1.0 * (1 - snap)) < 0.22)
    rgb += c["sun"] * (puff * st["dust"] * snap * power * alive * hold * 0.8)[:, None]

    # --- taut: the message
    if taut > 0.02:
        lit = taut * alive
        reply = (s.scene + (s.drops >= 2)) % 2 == 1
        late = (st["d"] * FINE / PACE).astype(int).clip(0, KEEP - 1)
        line = (wire | st["post"]) & (~st["far"] | (s.drops >= 2) & wire)
        said = st["sent"][late] * line
        white = said * st["hot"][late]
        if reply:                                           # from the far end, and they cross on the front
            late = (st["other"] * FINE / PACE).astype(int).clip(0, KEEP - 1)
            answer = st["sent"][late] * line
            left = st["u"] < 0
            said = np.where(high | st["post"] & left, said, 0)
            answer = np.where(~high & ~(st["post"] & left), answer, 0)
            rgb += c["sun"] * (answer * face * lit * (0.75 + 0.25 * kick))[:, None]
            white = white * (said > 0)
        rgb += c["glass"] * (said * face * lit * (0.75 + 0.35 * kick))[:, None]
        rgb += c["white"] * (white * face * lit * 0.55 * s.hero_light)[:, None]
        # Plucked: the wire itself, one blur along the top on each kick, in more pieces each time
        waves = 2 + ear.beats % 4 if s.drops >= 2 else 1
        shape = np.abs(np.sin(np.pi * waves * (st["u"] + 1) / 2))
        rgb += c["white"] * (wire * (shape > 1 - 0.8 * kick) * (high if s.drops < 2 else True) * face * kick * lit * 0.45)[:, None]

    # --- the glass, with the sun bent inside it
    st["bend"] += beats * (0.10 + 0.25 * power)
    ray = (st["ray"] + st["bend"]) % 1.0 < 0.30
    lamp = np.where(st["glass"], st["lamp"][st["knob"]], 0.0) * np.where(front, 1.0, 0.6)
    idle = st["glass"] * np.where(front, 0.30, 0.10) * rest
    rgb += c["deep"] * (idle * alive)[:, None]
    rgb += c["glass"] * (lamp * alive * (0.35 + 0.65 * max(hold, taut)) * (0.55 + 0.4 * taut))[:, None]
    rgb += c["sun"] * (st["glass"] * ray * (lamp * 0.8 + 0.7 * taut * face) * alive)[:, None]
    # On the drop the glass throws its light down the front, bright bars sliding off the knobs
    if s.since < 3:
        thrown = np.abs(1 - g.y - 1.1 * s.since) < 0.45
        rgb += c["white"] * ((wire | st["post"] & thrown) * face * np.clip(1 - s.since / 2.5, 0, 1) * alive * 0.8)[:, None]
    rgb *= max(s.light, 0.55 * s.hero_light)
