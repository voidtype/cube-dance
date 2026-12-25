"""A blacksmith's forge inside a ribcage. The heart is a lump of iron on one post. Ribs are hard,
slanted bands that hang from the spine at the back, and they are black until something heats them.
Every light has a temperature: a blow makes it white hot, then it cools through yellow and orange
to dull red and out, so every hit leaves its own cooling afterimage.

Hero: the hammer. A cold steel glint swings over the front of the frame and lands on the heart with
the snare, and heat bursts through the ribs from the heart outwards. Kicks only stir the heart.
Intro: one post, one heart, one swinging glint; each act lets the heat get a rib further.
Breakdown: the forge is out. The chest breathes in quench blue and each sung note is a breath that
travels out through the ribs. Drop: the full cage is struck, sparks fly along the bars, and every
eight bars the heart is somewhere else, with steel closing in on it from both sides. White heat is
kept for the drops; before them iron only gets orange. Halfway through a chorus a cold blade, a solid
sheet, turns a notch with every blow: it cuts a black gap in the ribs and burns white where it bites
them. Second drop: two hearts in opposite corners, a pair of blades, and where the blows meet the
metal welds blue white.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, inside, slab, turned

API = 1
SONG = {"title": "Hammer in My Heart (feat. Diane Charlemagne) (Black Sun Empire Remix)",
        "artist": "S.P.Y", "bpm": 175, "seconds": 335}
SWATCHES = {"gold": "#ff9a1a", "white": "#fff2d0",
            "steel": "#a8dcff", "quench": "#0a5cff"}
KNOBS = {"heat": Knob(1.0, 0.3, 1.4), "cooling": Knob(1.0, 0.4, 2.5)}
PADS = {"strike": Pad("fire", "white"), "quench": Pad("hold", "quench")}
# Where the heart hangs, in metres, scene by scene: always on a bar of the frame
HEARTS = np.array([[-1.3, 0.15, 1.3], [1.3, -0.35, 1.3], [0.0, 1.3, 1.3], [-1.3, -1.3, 0.0]], np.float32)


def setup(cube):
    p = cube.xyz.astype(np.float32)
    x, y, z = p.T
    # Ribs slope down from the spine and away from the breastbone, so they cut every bar as dashes
    hang = y + 0.55 * z + 0.5 * np.abs(x)
    far = [np.linalg.norm(p - h, axis=1) for h in HEARTS]
    # The cage is cut another way for each heart: chest, crossed chest, splayed ribs, hoops
    cages = [bands(hang, 0.92, 0.46), bands(y - 0.9 * x + 0.5 * z, 1.15, 0.5),
             bands(1.15 * np.abs(x) - 0.55 * y, 0.78, 0.46), bands(far[3], 0.74, 0.5)]
    # At the drop the plates are twice as wide as the ribs, with black seams between
    plates = [bands(hang, 0.92, 0.70), bands(y - 0.9 * x + 0.5 * z, 1.15, 0.70),
              bands(1.15 * np.abs(x) - 0.55 * y, 0.78, 0.70), bands(far[3], 0.74, 0.72)]
    warm = np.linspace(0, 1, 256)[:, None]  # what iron looks like at each temperature
    soot, ember, gold, white = (np.array(v) for v in ((0.0, 0, 0), (1.0, 0.13, 0), (1.0, 0.56, 0.08), (1.0, 0.95, 0.80)))
    iron = (soot + ember * np.clip(warm * 2.0, 0, 1) ** 1.4 + (gold - ember) * np.clip((warm - 0.4) / 0.3, 0, 1)
            + (white - gold) * np.clip((warm - 0.72) / 0.18, 0, 1)).astype(np.float32)
    return {"cages": cages, "plates": plates, "since": None, "kind": None, "turn": 0.0, "notch": 0, "iron": iron, "hero": Hero("voice"), "bass": Hero("bass"), "score": Score(), "at": Place(cube), "p": p,
            "hang": hang, "far": far, "back": [np.linalg.norm(p + h, axis=1) for h in HEARTS],
            "arm": np.degrees(np.arctan2(p[:, 1] - 0.15, 1.3 - p[:, 0])), "front": p[:, 2] > 1.12,
            "heat": np.zeros(cube.n, np.float32), "weld": np.zeros(cube.n, np.float32),
            "blows": [], "breaths": [], "sparks": Walkers(cube, 6), "fly": 0.0, "pulse": 0.0,
            "odd": 0.0, "lung": 0.0, "rest": False, "steady": 0.0, "again": False, "struck": 9.0, "act": 0}


def bands(hang, pitch, share, shift=0.0):
    """Hard-edged ribs: `share` of each `pitch` metres is metal."""
    gap = np.abs((hang / pitch + shift) % 1.0 - 0.5)
    return np.clip((share / 2 - gap) * pitch / 0.02 + 0.5, 0, 1)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    bass = st["bass"].hear(f.audio, ear, dt, s.span)
    if f.discontinuity:
        st["heat"][:] = st["weld"][:] = 0
        st["blows"], st["breaths"] = [], []
        st.update(rest=False, steady=0.0, again=False, fly=0.0, pulse=0.0, since=None, kind=None)
    alive = min(1.0, 3 * f.energy)

    # The song's last chorus comes back after a rest, and the deck calls it the outro
    st["rest"] = st["rest"] or s.drops > 0 and s.calm > 10
    st["steady"] = st["steady"] + beats if s.drive > 0.75 else 0.0
    song = f.track if f.track and f.track.phrase else None
    kind = song.phrase.kind if song else None
    if song:
        back = kind == "outro" and not st["again"] and ear.beat and s.drive > 0.6 and (
            st["kind"] not in (None, "outro") or st["steady"] > 2)
    else:
        back = st["rest"] and st["steady"] > 2 and ear.beat
    if not (kind == "outro" and st["kind"] != "outro" and not st["again"]) or back:
        st["kind"] = kind  # wait at the door of the outro until its first beat
    landed = s.drop or bool(back)
    if landed:
        st["since"], st["rest"] = ear.beats, False
        st["again"] = st["again"] or bool(back) or s.drops > 1
    forge = max(s.storm, 0.9 * s.drive * st["again"])
    full = forge > 0.4 and (kind in (None, "chorus", "outro") or s.since < 20)  # white heat allowed
    calm = float(np.clip(s.calm / 3, 0, 1))
    if f.pad["quench"].held:
        calm = 1.0
    eights = max(0, ear.beats - st["since"]) // 32 if st["since"] is not None else s.scene
    scene = int(eights + 2 * st["again"]) % 4 if full else 0
    far = st["far"][scene]
    two = st["again"] and full
    bladed = full and (eights % 2 == 1 if two else eights % 8 >= 4)

    # Which beats the snare is on
    if ear.snap:
        near = ear.beats + (f.audio.beat > 0.5)
        st["odd"] = 0.85 * st["odd"] + 0.15 * (1 if near % 2 else -1)
    odd = int(st["odd"] >= 0)

    # --- blows: a front of heat that runs out from the heart --------------------------
    st["struck"] += beats
    hit = ear.beat and ear.beats % 2 == odd and s.drive > 0.4 and st["struck"] > 1.2
    if hit or landed or f.pad["strike"].pressed:
        act = min(3, s.opened // 32)
        reach = 9.0 if full or landed else (0.75, 1.3, 1.9, 2.5)[act]
        st["blows"] = st["blows"][-3:] + [[0.0, reach, scene, 1.0 if full or landed else 0.8, landed]]
        st["notch"] += 1
        st["struck"], st["fly"] = 0.0, 1.0
        sp = st["sparks"]  # sparks leave from the corner nearest the heart
        home = int(np.linalg.norm(f.cube.corner_xyz - HEARTS[scene], axis=1).argmin())
        sp.start[:] = home
        if two:
            sp.start[3:] = home ^ 7
        sp.axis[:] = np.arange(6) % 3
        sp.along[:] = 0.0
    elif ear.kick or ear.beat and s.drive > 0.4:
        st["pulse"] = 1.0
        if forge > 0.4:
            st["blows"] = st["blows"][-3:] + [[0.0, 0.95, scene, 0.62, False]]
    ribs = st["cages"][scene]
    if landed:  # nothing old is left glowing under the first blow
        st["heat"][:] = st["weld"][:] = 0
        st["blows"] = st["blows"][-1:]
    heat, weld = st["heat"], st["weld"]
    cool = f.knob["cooling"]
    heat *= np.exp(-beats * cool / (0.55 if two else 0.7 if full else 0.85))
    heat[heat < 0.2] = 0  # cold iron is black
    weld *= np.exp(-beats * cool / 0.5)
    for b in st["blows"]:
        was, b[0] = b[0], b[0] + beats * (14 if b[4] else 4.2)
        metal = st["plates"][b[2]] if b[4] else ribs
        far_off = 40.0 if b[4] else 5.5  # the drop is as white at the far end as at the heart
        d = st["far"][b[2]]
        ring = (d >= was) & (d < b[0]) & (d < b[1])
        power = b[3] * np.minimum(1, 1.25 * np.exp(-d / far_off))
        np.maximum(heat, ring * metal * power, out=heat)
        if two and b[3] > 0.9:
            d2 = st["back"][b[2]]
            ring2 = (d2 >= was) & (d2 < b[0])
            np.maximum(heat, ring2 * metal * np.minimum(1, 1.25 * np.exp(-d2 / far_off)), out=heat)
            if was < 2.4 <= b[0] + 0.2:  # the two fronts have met: a seam between the hearts
                np.maximum(weld, np.clip((0.2 - np.abs(d - d2)) / 0.03, 0, 1), out=weld)
    st["blows"] = [b for b in st["blows"] if b[0] < min(b[1], 4.8)]

    # --- the bellows: the bass blows on the coals round the heart --------------------------
    glow = np.zeros(f.cube.n, np.float32)
    if forge > 0.05:
        near = np.minimum(far, st["back"][scene]) if two else far
        glow = 0.30 * ribs * np.clip((0.7 + 1.5 * bass.level - near) / 0.05, 0, 1) * forge * bass.level

    # --- the heart: a lump of iron that is never quite out --------------------------------
    st["pulse"] *= np.exp(-beats / 0.35)
    size = 0.26 + 0.10 * st["pulse"] + 0.17 * np.exp(-st["struck"] / 0.4)
    lump = np.clip((size - far) / 0.02, 0, 1)
    if two:
        lump = np.maximum(lump, np.clip((size - st["back"][scene]) / 0.02, 0, 1))
    core = lump * (0.36 + 0.3 * st["pulse"] + 0.6 * np.exp(-st["struck"] / 0.5)) * (1 - 0.5 * calm)

    # --- the blade: a sheet of cold steel that turns a notch with each blow -------------------
    st["turn"] += (st["notch"] - st["turn"]) * (1 - np.exp(-beats / 0.12))
    blade = None
    if bladed and st["struck"] < 8:
        turn = st["turn"] * 0.42
        d = slab(turned(st["p"], 0.5, 0.35, turn), 0.0)
        if two:
            d = np.minimum(d, slab(turned(st["p"], -0.6, 1.1, -turn), 0.0))
        cold = 1 - inside(d - 0.30)
        heat_seen, glow = heat * cold, glow * cold
        blade = inside(d - 0.10)
    else:
        heat_seen = heat

    t = np.maximum(np.maximum(heat_seen, glow), core) * f.knob["heat"] * alive
    rgb += st["iron"][(np.clip(t, 0, 1) * 255).astype(int)]
    rgb += c["steel"] * (weld * alive)[:, None]
    if blade is not None:
        bite = blade * ribs  # where steel and iron share the frame it burns white
        rgb *= (1 - blade)[:, None]
        ring = 0.45 + 0.55 * np.exp(-st["struck"] / 0.6)
        rgb += (c["quench"] * 0.75 + c["steel"] * 0.25) * ((blade - bite) * 0.7 * ring * alive)[:, None]
        rgb += c["white"] * (bite * ring * alive)[:, None]

    # --- sparks run off along the bars ------------------------------------------------------
    if st["fly"] > 0.05:
        st["fly"] *= np.exp(-beats / 0.7)
        st["sparks"].move(beats * st["fly"] * np.linspace(0.6, 1.9, 6))
        many = 6 if forge > 0.4 else 3
        dots = st["sparks"].light(0.10)[:, :many].max(axis=1)
        rgb += c["gold"] * (dots * min(1.0, 1.6 * st["fly"]) * alive)[:, None]

    # --- the breakdown: a chest breathing in quench blue --------------------------------------
    if calm > 0.02:
        st["lung"] += beats / 8
        air = 0.5 - 0.5 * np.cos(2 * np.pi * st["lung"])
        thin = bands(st["hang"], 0.92 + 0.12 * air, 0.14 + 0.16 * air)
        sung = 0.25 + 0.35 * h.level
        rgb += c["quench"] * (thin * sung * calm * alive * (g.up < 0.35 + 0.65 * air))[:, None]
        if h.note and (not st["breaths"] or st["breaths"][-1][0] > 0.5):
            st["breaths"] = st["breaths"][-3:] + [[0.0]]
        wide = bands(st["hang"], 0.92 + 0.12 * air, 0.42)
        for b in st["breaths"]:
            b[0] += beats * 0.85
            tail = b[0] - far
            on = np.clip(tail / 0.04, 0, 1) * np.clip(1 - tail / 0.8, 0, 1)
            fade = np.clip(1.5 - b[0] / 3.2, 0, 1) * calm * alive
            rgb += (c["quench"] + (c["steel"] - c["quench"]) * np.clip(on * 1.6 - 0.8, 0, 1)[:, None]) * (
                on * wide * fade)[:, None]
        st["breaths"] = [b for b in st["breaths"] if b[0] < 4.6]
    else:
        st["breaths"] = []
    rgb *= s.light
    # The last chorus isn't called one, so the dark beat before it is made here
    door = song.next_phrase_in if song and song.next_phrase and song.next_phrase.kind == "outro" else None
    if door is not None and door < 1.5 * s.span and s.drops and not st["again"]:
        rgb *= 0.04

    # --- the hammer: a glint of cold steel swings over the top and down on the heart -----------
    if s.drive > 0.4 and scene == 0:
        phase = ((ear.beats - odd) % 2 + f.audio.beat % 1.0) / 2
        angle = 88 * (1 - phase ** 2.6)
        steel = np.clip((5.0 - np.abs(st["arm"] - angle)) / 1.0, 0, 1) * st["front"] * (st["p"][:, 0] < 1.0)
        shown = min(1.0, 0.25 + 1.4 * phase) * alive * s.hero_light
        rgb *= (1 - steel * shown)[:, None]
        rgb += c["steel"] * (steel * shown)[:, None]
    elif s.drive > 0.4 and full and blade is None:  # elsewhere steel closes in along the bars from both sides
        phase = ((ear.beats - odd) % 2 + f.audio.beat % 1.0) / 2
        gone = 2.5 * (1 - phase ** 2.2)
        near = np.minimum(far, st["back"][scene]) if two else far
        steel = inside(np.abs(near - gone) - 0.10) * min(1.0, 0.1 + 1.6 * phase) * alive * s.hero_light
        rgb *= (1 - steel)[:, None]
        rgb += c["steel"] * steel[:, None]
    f.light("strike", c["white"], 0.2 + 0.8 * np.exp(-st["struck"]))
