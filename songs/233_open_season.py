"""Hunting season, reversed. The deer do the hunting and the prey is one small, nervous torch.

THE TORCH is the voice: a warm dot that trembles along the frame, bolts on the snare and throws a narrow
beam, lit only where the frame cuts it. THE ANTLERS are the bass: one beam of cold light climbs a post, forks at
the corner and grows tines, and each growl makes it lunge. Whatever the torch catches freezes bone white.
EYESHINE waits in the dark: pairs of dots either side of a corner that blink and turn up closest to the torch.

Intro and breakdown: darkness, the beam searching, eyes. Drop: two stags charge from opposite corners and
lock antlers halfway up two posts, throwing bone sparks. Then one deer always rises where the torch has just run to,
then a ring closes round it, then a great stag faces you. From the second drop the deer have
stolen the fire: their antlers burn, and what runs from them is a cold little ghost of a torch.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, Walkers, ball, inside, skin

API = 1
SONG = {"title": "Open Season", "artist": "Catching Cairo, LZee, Fade Black, Bastion", "bpm": 174, "seconds": 171}
SWATCHES = {"moss": "#08d89a", "bone": "#e8ffe6", "torch": "#ff8a1c", "ember": "#ff3608", "eye": "#d2ff20",
            "ghost": "#6fa8ff"}
KNOBS = {"antlers": Knob(1.0, 0.2, 1.4), "nerves": Knob(1.0, 0.2, 2.0)}
PADS = {"charge": Pad("fire", "bone"), "eyes": Pad("hold", "eye")}


def setup(cube):
    xyz, corners = np.asarray(cube.xyz), np.asarray(cube.corner_xyz)
    half = np.abs(corners).max()
    # The thin beam of an antler is the outermost strips. The tines use the whole depth of the truss.
    size = np.sort(np.abs(xyz), axis=1)
    outer = size[:, 1] > np.quantile(size[~np.asarray(cube.corners), 1], 0.55)
    deep, tree = [], []
    for c in corners:
        go = np.clip(np.abs(xyz - c) / (2 * half), 0, 1)
        deep.append(go.sum(axis=1))  # edges walked from the root: up the post, along, and back down
        far = go > 0.16
        tree.append(~(far[:, 0] & far[:, 2]) & ~((go[:, 1] < 0.16) & (far[:, 0] | far[:, 2]))
                    | (go[:, 1] > 0.16) & (far[:, 0] ^ far[:, 2]))
    eyes = []
    for c in corners:
        a, b = c * [0.68, 1, 1], c * [1, 1, 0.68]
        eyes.append(np.minimum(np.linalg.norm(xyz - a, axis=1), np.linalg.norm(xyz - b, axis=1)))
    return {"hero": Hero("bass"), "voice": Hero("voice"), "score": Score(), "at": Place(cube),
            "torch": Walkers(cube, 1), "deep": np.array(deep, np.float32), "tree": np.array(tree),
            "eyes": np.array(eyes, np.float32), "corners": corners, "outer": outer,
            "grow": np.zeros(8), "lunge": np.zeros(8), "open": np.zeros(8), "bolt": 0.0, "turn": 0,
            "look": np.array([0.0, 0.0, 1.0]), "aim": np.array([0.0, 0.0, 1.0]), "ring": 9.0, "root": 0,
            "clash": 0.0, "beats": 0.0, "wait": 0.0, "charge": 9.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, xyz, rng = st["hero"], st["at"], f.cube.xyz, f.cube.rng
    s = st["score"].follow(f, h)
    ear, storm, beats = s.ear, s.storm, f.dt / s.span
    voice = st["voice"].hear(f.audio, ear, f.dt, s.span)
    if f.discontinuity:
        st["grow"][:], st["lunge"][:], st["ring"], st["charge"] = 0, 0, 9.0, 9.0
    alive = min(1.0, 3 * f.energy)
    st["beats"] += beats
    st["charge"] += beats
    ease = lambda n: 1 - np.exp(-beats / n)
    if s.drop or f.pad["charge"].pressed:
        st["grow"][:], st["charge"] = 0.0, 0.0
        st["grow"][[0, 7] if s.drops % 2 else [5, 2]] = 1.3  # already at full height as the beat lands
    burning = s.drops >= 2
    cold, hot = (c["ember"], c["torch"]) if burning else (c["moss"], c["bone"])
    flame = c["ghost"] if burning else c["torch"]

    # --- the torch: creeps, trembles, bolts ---------------------------------------------------------
    walker = st["torch"]
    if ear.snap or s.drop or voice.note and storm < 0.4:
        st["bolt"] = 1.0
        st["aim"] = rng.normal(size=3) * [1, 0.7, 1] - 0.5 * walker.at[0]
        st["aim"] /= np.linalg.norm(st["aim"]) + 1e-6
    st["bolt"] *= np.exp(-beats / 0.5)
    walker.move(beats * f.knob["nerves"] * alive * (0.04 + (0.25 + 0.55 * storm) * st["bolt"]))
    here = walker.at[0]
    st["look"] = st["look"] + (st["aim"] - st["look"]) * ease(0.35 if storm > 0.4 else 1.6)
    look = (st["look"] / (np.linalg.norm(st["look"]) + 1e-6)).astype(np.float32)
    away = xyz - here.astype(np.float32)
    gap = np.linalg.norm(away, axis=1)
    ahead = away @ look
    side = np.sqrt(np.maximum(gap**2 - ahead**2, 0))
    beam = inside(np.where(ahead > 0.1, side - 0.17 * ahead - 0.04, 9.0), 0.03)

    # --- who's hunting --------------------------------------------------------------------------------
    reach = np.linalg.norm(st["corners"] - here, axis=1)
    want = np.zeros(8)
    scene = (s.scene + 2 * burning) % 4 if s.since > 32 else 0
    pack = storm > 0.35 or st["charge"] < 8
    if h.note:
        st["turn"] += 1
        # The stags take turns to lunge, and every fourth growl both go and the antlers lock
        both = st["turn"] % 4 == 0
    if pack and scene == 0:        # two stags, root to root across the cube
        pair = (0, 7) if s.drops % 2 else (5, 2)
        want[list(pair)] = 1.0
        if h.note:
            st["lunge"][list(pair) if both else pair[st["turn"] % 2]] = 1.0
        if st["charge"] < 8:       # they butt, back off and butt again, every two beats
            want[list(pair)] = 2.52 if st["charge"] % 2 < 1 else 0.9
            st["lunge"][:] = 0
    elif pack and scene == 1:      # whichever corner the torch has run to grows a deer
        st["wait"] -= beats
        if st["wait"] < 0:
            st["root"], st["wait"] = int(reach.argmin()), 4.0
        want[st["root"]] = 1.2
        if h.note:
            st["lunge"][st["root"]] = 1.0
    elif pack and scene == 2:      # the ring closes, only the burrs of the antlers show
        want[np.argsort(reach)[-3:]] = 0.42
        if h.note:
            st["lunge"][np.argsort(reach)[-3 + st["turn"] % 3]] = 0.6
    elif pack:                     # one great stag, both antlers from neighbouring corners
        flip = int(st["beats"] // 32) % 2
        roots = (2, 6) if flip else (0, 4)
        want[list(roots)] = 1.05
        if h.note:
            st["lunge"][list(roots)] = (1.0, 0.35) if st["turn"] % 2 else (0.35, 1.0)
    elif s.drive > 0.5:            # the verse: one antler, half grown
        want[int(reach.argmax())] = 0.85
        if h.note:
            st["lunge"][int(reach.argmax())] = 0.5
    if s.togo < 16:                # they hold their breath before a charge, and the horns sink back
        want *= max(0.35, s.togo / 16)
        st["lunge"] *= max(0.0, s.togo / 16 - 0.25)
    st["lunge"] *= np.exp(-beats / 0.9)
    goal = np.where(want > 0, np.minimum(want + 1.27 * st["lunge"], 2.52), 0)
    st["grow"] += (goal - st["grow"]) * np.where(goal > st["grow"], ease(0.22), ease(0.55))

    # --- antlers --------------------------------------------------------------------------------------
    blaze = float(np.exp(-max(0.0, st["charge"] - 0.6) / 0.8))  # the first blow: solid horn, white-hot
    lit, tips = np.zeros(f.cube.n, np.float32), np.zeros(f.cube.n, np.float32)
    for i in np.flatnonzero(st["grow"] > 0.06):
        d, long = st["deep"][i], st["grow"][i]
        on = st["tree"][i] & (d < long)
        tine = (d * 4.0 + 0.1) % 1.0 < 0.27
        horn = on * np.where(tine, 0.75, 0.42 * st["outer"])
        horn = np.maximum(horn, on * (d < 1.4) * blaze)  # only the post and the two forks, not the whole rack
        lit = np.maximum(lit, horn * (0.55 + 0.45 * h.level))
        tips = np.maximum(tips, on * (d > long - 0.13))
    if burning:                    # the stolen fire runs along the horn
        lit = lit * np.maximum(blaze, 0.65 + 0.5 * np.sin(6 * np.pi * (g.lane + st["deep"][0] - 0.5 * st["beats"])))
    power = f.knob["antlers"] * alive
    frozen = beam[:, None] * 0.9
    frozen = np.maximum(frozen, 0.45 * blaze)
    rgb += (cold * (1 - frozen) + hot * frozen) * (np.maximum(lit, 0) * power)[:, None]
    rgb += hot * (tips * (0.55 + 0.6 * h.level) * power)[:, None]
    # where two racks lock, a spark that jumps outwards
    locked = scene == 0 and np.sum(st["grow"] > 2.38) >= 2
    st["clash"] = 1.0 if locked else st["clash"] * np.exp(-beats / 0.7)
    if st["clash"] > 0.03 and scene == 0:
        knot = np.abs(g.y) * 1.3
        posts = g.post & (np.minimum(st["deep"][0], st["deep"][7]) > 1.2 if s.drops % 2 else
                          np.minimum(st["deep"][5], st["deep"][2]) > 1.2)
        rgb += c["bone"] * (posts * (knot < 0.10 + 0.30 * (1 - st["clash"])) * st["clash"] * 1.3 * alive)[:, None]

    # --- the ring that closes on the torch --------------------------------------------------------------
    if pack and scene == 2:
        st["ring"] -= beats * 0.55
        if st["ring"] < 0.25 or st["ring"] > 3.4:
            st["ring"], st["bolt"] = 3.0, 1.0
        shell = skin(ball(away, st["ring"]), 0.13)
        rgb += hot * (shell * (0.55 + 0.45 * h.level) * power)[:, None]
        rgb += cold * (skin(ball(away, st["ring"] + 0.42), 0.09) * 0.6 * power)[:, None]
    else:
        st["ring"] = 9.0

    # --- eyeshine --------------------------------------------------------------------------------------
    blink = (st["beats"] * 0.125 + np.arange(8) * 0.383) % 1.0
    dark = max(1 - storm, 0.8 * (scene == 2), f.pad["eyes"].held)
    near = np.argsort(np.argsort(reach))
    seen = (near >= 1) & (near <= (2 + 3 * min(1, s.calm / 24) + 2 * (scene == 2))) & (blink > 0.12) | f.pad["eyes"].held
    st["open"] += (seen * dark - st["open"]) * ease(0.12)
    for i in np.flatnonzero(st["open"] > 0.03):
        rgb += c["eye"] * (np.clip((0.12 * st["open"][i] + 0.02 - st["eyes"][i]) / 0.03, 0, 1)
                           * st["open"][i] * alive * 0.95)[:, None]

    rgb *= (s.light * np.clip((gap - 0.6) / 0.15, 0.1, 1))[:, None]  # a gap of dark round the prey

    # --- the torch, on top: hot heart, flickering edge, hard beam -----------------------------------------
    flicker = 0.8 + 0.2 * np.sin(st["beats"] * 9.1) * np.sin(st["beats"] * 5.3)
    glow = alive * s.hero_light * (0.55 + 0.45 * max(voice.level, 0.6 * st["bolt"]))
    if st["charge"] < 1.0:
        glow *= 0.1               # blown out as they charge
    rgb += flame * (beam * np.clip(1.15 - ahead / 3.6, 0.15, 1) * glow * (0.75 - 0.25 * storm))[:, None]
    rgb += flame * (np.clip(((0.42 + 0.3 * storm) * flicker - gap) / 0.12, 0, 1) * glow)[:, None]
    rgb += c["bone"] * (np.clip((0.20 + 0.06 * storm - gap) / 0.05, 0, 1) * glow)[:, None]
