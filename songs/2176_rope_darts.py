"""Rope darts by firelight. In the verse there is one weight: white-hot, a short solid tail of orange, a dull smoulder
where it has been, whirled round the crowd's side on a cord that lengthens and shortens and is yanked by every kick.
When the drums land a second one comes in, blood red. The two cross on the beat and wrap the front posts in thick solid
coils, orange on the right and red on the left, squeezed by each kick. Then the coils unwind along the roof and the
ground until they run into each other and push back and forth. After a long quiet stretch they come unwound at once.
Between the coils both weights whirl together, opposite ways."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "05-the_prodigy-warriors_dance_(kicks_like_a_mule_remix)", "artist": "", "bpm": 128.0, "seconds": 308}
SWATCHES = {"flame": "#ff5a00", "blood": "#e8101c", "tuft": "#ffe9b0", "coal": "#6a1c04"}
FLAME, BLOOD, TUFT, COAL = range(4)


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    post, front = g.post | g.corner, z > 0.71
    wrap = np.arctan2(z - 0.86 * np.sign(z), x - 0.86 * np.sign(x)) / TAU
    return {"hero": Hero("drums"), "score": Score(), "x": x, "y": y, "post": post, "front": front, "right": x > 0,
            "rail": ~post & (np.abs(x) < 0.76),                         # the roof and ground bars that run across
            "turned": ((np.arctan2(y, x) / TAU) - 0.10 * (1 - z)).astype(np.float32),   # the back trails behind
            "radius": np.hypot(x, y).astype(np.float32), "coil": (y * 1.15 + 0.22 * wrap).astype(np.float32),
            "far": np.where(front, 1.0, np.where(z > -0.7, 0.55, 0.40)).astype(np.float32),
            "turn": 0.0, "kick": 0.0, "snap": 0.0, "clash": 0.0, "met": False,
            "slow": 0.0, "heard": 0.0, "rest": 0.0, "shot": 999.0, "fights": 0, "wide": False}


def whirl(ink, st, tone, way, cord, tail, head, smoulder):
    """One weight on a cord, seen from the front: white, then a solid tail, then what still glows."""
    behind = (st["turn"] - way * st["turned"] + (0.5 if way < 0 else 0.0)) % 1.0
    held = st["radius"] < cord
    ink[COAL] += (behind < smoulder) * (behind >= tail) * st["far"] * 0.50
    lit = held & (behind < tail)
    ink[:, lit] = 0
    ink[tone] += lit * st["far"] * 1.15
    tip = held & (behind < head)
    ink[:, tip] = 0
    ink[TUFT] += tip * st["far"]


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    ear, x, y, post, front, right, far = s.ear, st["x"], st["y"], st["post"], st["front"], st["right"], st["far"]
    beats, alive, drive = f.dt / s.span, min(1.0, 3 * f.energy), max(s.drive, ear.drive, 0.85 * f.energy)  # a break can be loud with no bass
    if f.discontinuity:
        st.update(shot=999.0, slow=0.0, heard=0.0, rest=0.0, fights=0, wide=False, clash=0.0, met=False)
    if ear.kick and st["kick"] < 0.5:
        st["kick"] = 1.0
    if ear.snap and st["snap"] < 0.25:
        st["snap"] = 1.0
    st["kick"] *= np.exp(-beats / 0.6)
    st["snap"] *= np.exp(-beats / 0.5)
    st["clash"] *= np.exp(-beats / 0.8)
    kick, snap = st["kick"] * (0.3 + 0.7 * drive), st["snap"] * (0.2 + 0.8 * drive)

    # --- when the fight starts: the weight of the drums is back after a quieter stretch
    loud, full = getattr(ear, "_loud", 0.0), max(getattr(ear, "_full", 0.0), 1e-3)
    weight = loud / full
    st["heard"] += beats
    st["shot"] = min(999.0, st["shot"] + beats)
    back = st["rest"] >= 8 and weight > 0.82
    jump = st["heard"] > 24 and st["shot"] > 24 and loud > 1.45 * st["slow"] and weight > 0.80
    if st["shot"] > 14 and (s.drop or (ear.beat or ear.kick) and (back or jump)):
        st["wide"] = st["fights"] > 0 and st["shot"] > 96
        st["shot"], st["rest"], st["met"] = 0.0, 0.0, False
        st["fights"] += 1
    st["rest"] = st["rest"] + beats if weight < 0.72 else 0.0 if weight > 0.82 else st["rest"]
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-beats / (2 if st["heard"] < 8 else 12)))
    t = st["shot"]
    fight = t < 999 and (t < 4 or st["rest"] < 6)
    # What the two do, 16 beats at a time: coils, unwound, both whirling, coils
    part = int(t // 16) % 4
    act = 0 if not fight else (2, 1, 3, 1)[part] if st["wide"] else (1, 2, 3, 2)[part]

    ink = np.zeros((4, len(x)), np.float32)
    st["turn"] += beats * (0.06 + drive * (0.10 + 0.32 * st["kick"]))  # the kick yanks the cord, so it never turns evenly
    cord = 1.32 + 0.20 * np.sin(TAU * st["turn"] / 5) + 0.12 * ear.rumble
    if act == 0:
        whirl(ink, st, FLAME, 1, cord, 0.13 + 0.03 * kick, 0.035 + 0.05 * snap, 0.45)
    elif act == 3:
        whirl(ink, st, FLAME, 1, cord + 0.15, 0.24 + 0.05 * kick, 0.04 + 0.04 * snap, 0.0)
        whirl(ink, st, BLOOD, -1, cord + 0.15, 0.24 + 0.05 * kick, 0.04 + 0.04 * snap, 0.0)
    else:
        # The coils: broad solid bands that climb the right post and sink down the left, breathing with the kick
        q = t % 16 if t >= 16 else t
        reach = np.clip((t - 0.2) / 1.3, 0, 1) * 2.2
        out = 0.0
        if act == 2:                               # unwound: 1.5 beats out, a shove either way, 1 beat home
            u = (q - (1.0 if t < 16 else 0.0)) % 8
            out = float(np.clip(min(u / 1.5, (8 - u) / 1.0), 0, 1)) if q >= 1 or t >= 16 else 0.0
        broad = 0.80 + 0.12 * kick - 0.10 * out
        up = ((st["coil"] - 0.30 * st["turn"]) % 1.0 < broad) & (y + 1.05 < reach) & right
        down = ((-st["coil"] - 0.30 * st["turn"]) % 1.0 < broad) & (1.05 - y < reach) & ~right
        ink[FLAME] += post * up * far * (0.90 + 0.35 * kick)
        ink[BLOOD] += post * down * far * (1.05 + 0.30 * kick)
        ring = post & front & (np.abs(np.abs(y) - st["kick"]) < 0.12)
        if reach > 2.1:
            ink[:, ring] *= 1 - kick
            ink[TUFT] += ring * kick
        if out > 0:
            mid = 0.32 * np.sin(TAU * q / 4) * (out >= 1)   # where they meet
            rail = st["rail"]
            orange, red = rail & (x > mid + 0.78 * (1 - out) * (1 - mid)), rail & (x < mid - 0.78 * (1 - out) * (1 + mid))
            ink[FLAME] += orange * far * (0.90 + 0.35 * kick)
            ink[BLOOD] += red * far * (1.05 + 0.30 * kick)
            if out >= 1:
                if not st["met"]:
                    st["met"], st["clash"] = True, 1.0
                seam = rail & (np.abs(x - mid) < 0.09 + 0.35 * st["clash"] + 0.08 * snap)
                ink[:, seam] = 0
                ink[TUFT] += seam * far
            else:
                st["met"] = False
        if t < 1.2:                                # loosed: they cross on the beat, one over the roof, one along the ground
            at = -1.2 + 2.6 * t
            for tone, bar, way in ((FLAME, y < 0, 1), (BLOOD, y > 0, -1)):
                behind = at - way * x
                line = front & (np.abs(y) > 0.71) & bar & (behind > 0) & (behind < 1.5)
                ink[:, line] = 0
                ink[tone] += line * 1.15
                tip = line & (behind < 0.22)
                ink[:, tip] = 0
                ink[TUFT] += tip

    ink *= alive * ((0.55 + 0.30 * drive) if act == 0 else (0.80 + 0.30 * drive)) * min(1.0, s.light)
    rgb += ink.T @ np.stack([c["flame"], c["blood"], c["tuft"], c["coal"]])
    np.clip(rgb, 0, 1, out=rgb)
