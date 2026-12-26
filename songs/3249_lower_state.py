"""An atom coming down in the world. The cube is a ladder of six energy levels, and one white dot orbits the top
one so fast it's nearly a line. It can't slide, only fall a whole rung on a beat, and each fall spits out one
exact colour: violet, cyan, acid green, sodium orange, furnace red, each lower, longer and dirtier. A squelch of
the acid line kicks it back up a step.

When the drums are full, others fall in lockstep below it. On the drop it slams to the floor and a hundred go
down after it, floor by floor, while a red beam runs up the side rails and punches out through the front on the
distorted hits. Later the whole gas condenses into one solid rung, then two gases cross, one falling, one pumped
back up. In a breakdown there's only the dot, its ladder and the odd slow fall.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lower State Of Consciousness - Justice Remix", "artist": "ZZT/Justice", "bpm": 121, "seconds": 326}
SWATCHES = {"furnace": "#ff1200", "sodium": "#ff7a00", "acid": "#8cff00", "cyan": "#00d8ff", "violet": "#7a18ff",
            "excited": "#d060ff", "white": "#ffffff"}
LADDER = ("furnace", "sodium", "acid", "cyan", "violet", "excited")
SLOTS = 24


def setup(cube):
    at = Place(cube)
    y01 = np.clip((at.y + 1) / 2, 0, 0.9999)
    front = at.z > 0.7
    rail_z = (np.abs(at.x) > 0.7) & ~at.post & (np.abs(at.y) > 0.7)
    rng = cube.rng
    return {
        "hero": Hero("lead", 300, 1500), "bass": Hero("bass", 45, 260), "score": Score(), "level": (y01 * 6).astype(np.float32),
        "rung": (y01 * 6).astype(int), "around": at.around.astype(np.float32), "front": front, "z": at.z,
        "near": np.where(front, 1.0, 0.35).astype(np.float32), "rail": rail_z,
        "tick": front & at.post & (np.abs((y01 * 6) % 1 - 0.5) < 0.09),
        "gas": rng.random((6, SLOTS)).astype(np.float32), "gas2": rng.random((6, SLOTS)).astype(np.float32),
        "thin": np.where(front, 0.42, 0.13).astype(np.float32),
        "e": 5, "phase": 0.0, "flash": np.zeros(6), "steps": 0, "since": 9.0, "beam": 9.0, "land": 0.0,
        "turn": 0.0, "bar": 0, "gap": 9.0, "jolt": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    low = st["bass"].hear(f.audio, ear, dt, s.span)
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    scene, rung, level = s.scene % 3, st["rung"], st["level"]
    if f.discontinuity:
        st["flash"][:] = 0
        st.update(beam=9.0, land=0.0, e=5)
    colours = np.array([c[name] for name in LADDER], np.float32)

    # --- one beat, one rung ---
    st["since"] += beats
    st["gap"] += beats
    st["beam"] += beats
    st["flash"] *= np.exp(-beats / np.linspace(1.3, 0.45, 6))  # the lower, the longer
    st["land"] *= np.exp(-beats / 0.9)
    st["jolt"] *= np.exp(-beats / 0.5)
    if ear.beat:
        st["bar"] += 1
        if drive > 0.4 or st["bar"] % 4 == 0:
            st["steps"] += 1
            st["since"] = 0.0
            st["e"] = st["e"] - 1 if st["e"] > 0 else 5
            if st["e"] < 5:
                st["flash"][st["e"]] = 1.0
            if st["e"] == 0:
                st["land"] = 1.0
    if s.drop:
        st["e"], st["land"], st["beam"] = 0, 1.0, 0.0
        st["flash"][:] = 1.0
    elif h.note and st["gap"] > 0.45:
        st["gap"], st["jolt"] = 0.0, 1.0
        st["e"] = min(5, st["e"] + 1)
    if low.note and st["beam"] > 0.9 and drive > 0.5:
        st["beam"] = 0.0
    way = 0 if f.freeze else 1
    st["phase"] = (st["phase"] + way * beats * (0.5 + 0.5 * drive)) % 1.0
    st["turn"] = (st["turn"] + way * beats / 32) % 1.0
    # New atoms arrive with a quick slip, not a slide
    slip = max(0.0, 1 - st["since"] / 0.18)
    hush = np.clip(s.togo / 8, 0.12, 1.0)  # the gas thins out before a drop

    # --- the empty ladder ---
    rgb[st["tick"]] += colours[rung[st["tick"]]] * (0.3 * alive * hush)

    # --- the light each fall gives off: a whole rung across the front, a piece of it behind ---
    arc = (st["around"] * 4 + rung * 0.31) % 1.0 < 0.3
    spit = st["flash"][rung] * (st["front"] + 0.6 * arc * ~st["front"])
    spit = spit * np.where(rung == 5, 0.4, 1.0) * (0.3 + 0.2 * drive + 0.35 * storm)
    rgb += spit[:, None] * colours[rung]

    # --- the others ---
    crowd = drive * (0.45 + 0.55 * storm)
    if crowd > 0.03:
        slot = ((st["around"] + st["turn"]) * SLOTS).astype(int) % SLOTS
        fell = level - slip
        k = np.floor(fell).astype(int)
        solid = (fell - k > 0.12) & (fell - k < 0.88)  # a dark gap keeps the floors apart
        thump = 0.4 + 0.6 * np.exp(-st["since"] / 0.6)
        if storm > 0.4 and scene == 1:  # condensed: one solid rung goes down, two storeys behind it a second
            on = ((k + st["steps"]) % 3 == 0) & (st["front"] | (slot % 4 == 0))
            rgb += (on * solid * thump * hush)[:, None] * colours[rung]
        else:
            on = st["gas"][(k + st["steps"]) % 6, slot] < st["thin"] * (0.6 + 0.4 * storm)
            rgb += (on * solid * thump * crowd * hush * st["near"])[:, None] * colours[rung]
            if storm > 0.4 and scene == 2:  # pumped: a white-hot gas goes up through the falling one
                up = level + slip
                j = np.floor(up).astype(int)
                on = st["gas2"][(j - st["steps"]) % 6, slot] < 0.45 * st["thin"]
                rgb += (on * solid * thump * hush * st["near"] * 0.7)[:, None] * c["white"]

    # --- the beam comes up the side rails and out through the front ---
    age = st["beam"]
    if age < 2.5 and drive > 0.3:
        head = -1.0 + 2.0 * age / 0.3
        behind = head - st["z"]
        run = st["rail"] * (behind > 0) * np.exp(-np.maximum(behind, 0) / 0.9) * np.exp(-age / 0.8) * (0.3 + 0.7 * storm)
        out = st["front"] * (np.abs(level - 3) > 2.35) * np.clip((age - 0.25) * 12, 0, 1) * np.exp(-max(0, age - 0.3) / 0.5) * np.where(level > 3, storm > 0.6, 1.0)
        punch = (run + (0.35 + 0.65 * storm) * out) * hush
        rgb *= (1 - 0.8 * np.minimum(1, punch))[:, None]
        rgb += punch[:, None] * c["furnace"]
    furnace = (level < 1) * (st["front"] + 0.35 * storm * ~st["front"]) * st["land"] * (0.3 + 0.7 * storm)
    rgb += furnace[:, None] * c["furnace"]
    rgb *= s.light * (1 - 0.35 * st["jolt"])

    # --- the atom itself: a white head and a tail as long as its excitement ---
    here = rung == st["e"]
    tail = 0.10 + 0.05 * st["e"]
    gap = (st["phase"] - st["around"]) * 2 % 1.0 / 2  # one on each side, so the front is never left alone
    line = here * np.where(gap < 0.055, 1.0, 0.75 * np.clip(1 - gap / tail, 0, 1))
    hot = np.where(gap < 0.055, 1.0, 0.25)[:, None]
    tone = c["white"] * hot + colours[st["e"]] * (1 - hot)
    rgb *= (1 - 0.9 * np.minimum(1, line * alive))[:, None]
    rgb += (line * alive * s.hero_light * (0.75 + 0.45 * max(h.level, st["jolt"])))[:, None] * tone
    if st["jolt"] > 0.03:  # a squelch lights the step it was kicked up through
        leap = st["front"] & (np.abs(level - st["e"]) < 0.5)
        rgb += (leap * st["jolt"] * s.hero_light * alive)[:, None] * c["white"]
