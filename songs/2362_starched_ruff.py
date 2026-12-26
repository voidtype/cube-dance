"""A portrait in a starched ruff over black velvet. White collars pleated into stiff lobes sit round the floor and the
roof, and a loose one nods between them on the bass. Each snare crimps the pleats one tighter. The drop yanks the thread:
the collar springs out into one long zigzag ribbon that slaps across every face, stepping on the kick, wine red on its other
side. Later a gold-edged second ribbon crosses it, and the collars come back to chop up and down the posts. Whoever is
singing strings gold pearls along the front of the roof, one a syllable."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Wheelgunner (Vox)", "artist": "Justin Martin & Ardalan", "bpm": 126.0, "seconds": 433}
SWATCHES = {"starch": "#f2f4ff", "fold": "#4a64c8", "wine": "#b00028", "velvet": "#38000f", "gold": "#ffb01e"}


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    a = 1.3
    front, right, back = (z >= np.abs(x)), (x > np.abs(z)), (-z >= np.abs(x))
    # One lap of the frame is 4, with the middle of the front at 0
    lap = np.where(front, x, np.where(right, 2 * a - z, np.where(back, 4 * a - x, 6 * a + z))) / (2 * a) % 4
    pearls = np.linspace(-1.0, 1.0, 7)
    bead = np.hypot(np.abs(x[:, None] - pearls[None]), 1.0 * (y[:, None] - 1.2))
    bead[z < 0.95] = 9
    return {"bass": Hero("bass", 45, 240), "voice": Hero("voice", 280, 1500), "score": Score(), "x": x, "y": y, "z": z,
            "lap": lap.astype(np.float32), "side": np.where(z > 0.95, 1.0, np.where(z > -0.95, 0.75, 0.45)).astype(np.float32),
            "bead": bead.min(axis=1).astype(np.float32), "which": bead.argmin(axis=1),
            "weave": (2.4 * y + 1.5 * np.pi * lap).astype(np.float32), "lit": np.zeros(7), "nth": 0, "crimp": 2.0, "folds": 2.0, "nod": 0.0,
            "lean": 0.0, "way": 1, "step": 0.0, "slide": 0.0, "slap": 0.0, "chop": 0, "level": 0.0, "float": 0.0}


def collar(st, high, folds, fat):
    """One pleated row round the frame at this height: white lobes, blue in the folds."""
    folds, fat = float(folds), float(fat)
    lobe = np.abs(np.cos(np.pi * folds * st["lap"]))
    off = np.abs(st["y"] - high)
    return np.clip((fat * (0.35 + 0.65 * lobe) - off) * 25, 0, 1), np.clip(lobe * 1.7 - 0.45, 0, 1)


def ribbon(st, waves, slide, size, fat):
    """A zigzag from floor to roof, wrapped round all four faces."""
    slide, size, fat = float(slide % 1.0), float(size), float(fat)
    t = (waves * st["lap"] + slide) % 1.0
    line = (4 * np.abs(t - 0.5) - 1) * 1.22 * size
    reach = fat * (1 + 0.55 * waves * size)          # a steeper ribbon is cut longer by a post
    return np.clip((reach - np.abs(st["y"] - line)) * 14, 0, 1), t < 0.5


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["bass"])
    ear, beats, voice, bass = s.ear, f.dt / s.span, st["voice"], st["bass"]
    voice.hear(f.audio, ear, f.dt, s.span)
    y, side = st["y"], st["side"]
    if f.discontinuity:
        st["lit"][:] = 0
        st.update(crimp=2.0, slap=0.0)
    alive = min(1.0, 4 * f.energy)
    hold = float(np.clip(s.togo / 8, 0.2, 1)) if s.togo < 8 else 1.0
    sprung = s.since < 999 and (s.storm > 0.45 or s.since < 8)
    calm = s.drive < 0.45 and not sprung

    # --- hands on the thread
    if ear.snap:
        st["crimp"] = st["crimp"] + 1 if st["crimp"] < 6 else 2.0
        st["slap"] = 1.0
    if ear.beat:
        st["way"] = -st["way"]
        st["chop"] += 1
        st["step"] += 0.25
    if bass.note:
        st["nod"] = 1.0
    st["nod"] *= np.exp(-beats / 0.5)
    st["slap"] *= np.exp(-beats / 0.35)
    st["folds"] += (st["crimp"] - st["folds"]) * (1 - np.exp(-beats / 0.10))
    st["slide"] += (st["step"] - st["slide"]) * (1 - np.exp(-beats / 0.12))
    st["lean"] += (st["way"] * (0.35 + 0.35 * bass.level) - st["lean"]) * (1 - np.exp(-beats / 0.18))
    st["float"] += beats

    white = np.zeros_like(y)
    blue = np.zeros_like(y)
    red = np.zeros_like(y)
    gold = np.zeros_like(y)

    def row(high, folds, fat, power=1.0):
        on, lobe = collar(st, high, folds, fat)
        np.maximum(white, on * lobe * power, out=white)
        np.maximum(blue, on * (1 - lobe) * power, out=blue)

    if sprung:
        scene = (s.scene + (2 if s.drops >= 2 else 0)) % 4
        size = 1 - np.exp(-2.2 * s.since) * np.cos(5 * s.since) if s.since < 5 else 1.0
        fat = 0.27 + 0.14 * st["slap"] + 0.08 * ear.thump
        if scene < 3:
            waves = 2 if scene == 1 else 1
            slide = st["slide"] if s.drops < 2 else st["slide"] * 0.5 + 0.12 * st["float"]
            on, face = ribbon(st, waves, slide, size, fat)
            white += on * np.where(face, 1.0, 0.0)
            red += on * np.where(face, 0.0, 1.0)
            if scene == 2:
                over, _ = ribbon(st, waves, 0.5 - slide, size, fat * 0.62)
                gold += over * (0.75 + 0.25 * bass.level)
            else:                                    # what's left of the collar, still on the floor
                row(-1.2, st["folds"], 0.17 + 0.1 * st["nod"], 0.10 + 0.55 * st["nod"])
        else:                                        # the collars chop up and down in opposite ways
            to = (-1.2, -0.4, 0.4, 1.2, 0.4, -0.4)[st["chop"] % 6]
            st["level"] += (to - st["level"]) * (1 - np.exp(-beats / 0.10))
            row(float(st["level"]), st["folds"], 0.34)
            row(-float(st["level"]), st["folds"], 0.34)
            red += (np.abs(y) > 1.0) * (0.25 + 0.6 * st["slap"]) * (white < 0.05)
    elif calm:
        # One collar comes loose and floats, tipping slowly from the floor to the roof
        t = st["float"] / 16 * 2 * np.pi
        high = float(0.25 * np.sin(t * 0.5)) + float(0.95 * np.sin(t) / 1.3) * st["z"] + float(0.45 * np.cos(t * 0.7) / 1.3) * st["x"]
        row(high, st["folds"], 0.30)
        row(-1.2, 3, 0.20, 0.30 + 0.5 * voice.level)
    else:
        row(-1.2, st["folds"], 0.24 + 0.22 * st["nod"])
        row(-0.1 + float(st["lean"] / 1.3) * st["x"], st["folds"], 0.27 + 0.08 * ear.thump)
        if s.opened >= 32 or s.drops:
            row(1.2, st["folds"], 0.20 + 0.14 * st["slap"], 0.65 + 0.35 * st["slap"])

    # --- velvet: nearly black, a slow sheen of wine on the uprights
    sheen = np.maximum(np.sin(st["weave"] + float(0.2 * st["float"] % (2 * np.pi))), 0)
    rgb += c["velvet"] * (sheen * sheen * sheen * float((0.55 if calm else 0.30) * alive) * side)[:, None]
    dim = side * float(alive * hold)
    rgb += c["starch"] * (white * dim * (0.82 + 0.18 * ear.thump))[:, None]
    rgb += c["fold"] * (blue * dim * 0.55)[:, None]
    rgb += c["wine"] * (red * dim * (0.85 + 0.15 * ear.thump))[:, None]
    if gold.any():
        rgb *= (1 - np.minimum(gold, 1))[:, None]
        rgb += c["gold"] * (gold * dim)[:, None]
    rgb *= s.light

    # --- pearls for the voice
    if voice.note and alive > 0.3:
        st["nth"] = (st["nth"] + 1) % 7
        st["lit"][st["nth"]] = 1.0
    keep = st["lit"][st["nth"]]
    st["lit"] *= np.exp(-beats / 1.6)
    if voice.on:
        st["lit"][st["nth"]] = keep
    if st["lit"].max() > 0.03:
        near, power = st["bead"], st["lit"].astype(np.float32)[st["which"]]
        rgb *= (1 - (near < 0.23) * power * (0.4 if sprung else 1.0))[:, None]
        rgb += c["gold"] * (np.clip((0.17 - near) * 25, 0, 1) * power * float(s.hero_light * alive * 1.1))[:, None]
