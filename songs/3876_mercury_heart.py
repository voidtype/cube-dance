"""The beating heart of mercury. A fat silver blob fills the front of the cube and beats like jelly: three
lobes up, round, three lobes down. A rusty iron nail stabs down the right front post, touches it with an
orange spark, and it flinches the other way. A rose shimmer crawls over the skin and the guitars make its
edge ragged; the snare sends an acid ring to the back. The drop bursts it into beads that shoot from the
front, round the corners and to the back, kicking as they go, and slam home into one on the eighth beat."""
import numpy as np
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Chemical Heart", "artist": "Grinspoon", "bpm": 154, "seconds": 279}
SWATCHES = {"silver": "#dce8ff", "rose": "#ff3a4e", "rust": "#a82a10", "acid": "#b4ff28", "spark": "#ffb040"}


def setup(cube):
    g = Place(cube)
    axis = np.abs(np.stack((g.x, g.y, g.z), 1)).argmin(axis=1)
    deep, front = axis == 2, g.z > 0
    along = np.where(axis == 0, np.abs(g.x), np.abs(g.y))
    # The way a bead goes: middle of a front edge, corner, down the side, middle of a back edge
    path = np.where(deep, 2 - g.z, np.where(front, along, 4 - along))
    turn = np.arctan2(g.y, g.x)
    return {"hero": Hero("stab", 300, 1800), "score": Score(), "g": g,
            "face": np.flatnonzero(front & ~deep), "back": np.flatnonzero(~front & ~deep),
            "deep": np.flatnonzero(deep), "nail": np.flatnonzero((axis == 1) & front & (g.x > 0)),
            "path": path.astype(np.float32), "turn": turn.astype(np.float32),
            "r": np.hypot(g.x, g.y).astype(np.float32), "level": axis == 0,
            "lobe": 0.0, "speed": 0.0, "way": 1.0, "n": 0, "ph": 1.0, "fat": 1.0, "flow": 0.0, "roll": 0.0,
            "rings": [], "spark": 0.0, "tip": 1.1, "since": 0}


def render(f, rgb):
    m, h, g, c = f.state, f.state["hero"], f.state["g"], f.colour
    s = m["score"].follow(f, h)
    ear, step = s.ear, min(0.12, f.dt / s.span)
    if f.discontinuity:
        m["rings"].clear()
        m["lobe"] = m["speed"] = 0.0
    alive = min(1.0, 3 * f.energy)
    storm, busy = s.storm > 0.6, s.drive > 0.45
    scene = (s.scene + max(0, s.drops - 1)) % 4 if storm else -1

    m["ph"] += step
    if ear.beat or ear.kick and m["ph"] > 0.45:  # a kick off the beat makes it stumble
        m["n"] += 1
        m["ph"], m["way"] = 0.0, -m["way"]
        m["spark"] = 1.0 if m["way"] > 0 else 0.0
    # A drop of liquid on a spring, so it wobbles past its new shape and settles
    beating = busy or storm
    size = (0.31 + 0.10 * storm) if beating else 0.13
    aim = m["way"] * size if beating else size * np.sin(m["flow"] * 0.7)
    m["speed"] += (np.square(TAU * 0.95) * (aim - m["lobe"]) - 4.2 * m["speed"]) * step
    m["lobe"] += m["speed"] * step
    m["lobe"] = float(np.clip(m["lobe"], -0.6, 0.6))
    m["flow"] += step * (0.35 + 1.2 * s.drive)
    m["roll"] += step * (0.35 if scene == 3 else 0.0)
    if scene != 3:
        m["roll"] *= np.exp(-step / 0.5)
    want = 1.00 + 0.05 * ear.rumble * s.drive + 0.13 * storm
    m["fat"] += (want - m["fat"]) * (1 - np.exp(-step / 0.5))
    flinch = 0.13 * np.exp(-m["ph"] / 0.14) * beating
    lobes = 5 if scene == 3 else 3

    # Beads: eight beats out and home again. One blob the rest of the time.
    beads = scene in (0, 2)
    cycle = (s.since if s.since < 900 else 0.0) % 8
    out = 0.0
    if beads:
        out = np.interp(cycle, (0, 3.5, 4.5, 7.6, 8), (0, 3.9, 3.9, 0.25, 0))
    whole = 1.0 if not beads else float(np.clip(1 - 2.5 * out, 0, 1))
    home = np.exp(-cycle / 0.6) if beads else 0.0

    def blob(i, lobe, fat, body, edge):
        """Its silhouette on one face: skin bright, belly dimmer, hard outside."""
        a = m["turn"][i] - m["roll"]
        rough = 0.10 * h.level * np.sin(23 * a + 9 * m["flow"]) * np.sin(11 * a - 14 * m["flow"])
        depth = fat - flinch + lobe * np.sin(-lobes * a) + rough - m["r"][i]
        hot = (depth > 0) & (depth < 0.07 + 0.09 * h.level)
        sheen = np.sin(7 * a + 3 * m["flow"] + 5 * m["r"][i]) > 0.45
        tone = np.where(sheen[:, None], c["rose"] * 0.95, body)
        tone = np.where(hot[:, None], edge, tone)
        return tone * (depth > 0)[:, None]

    # --- the back of the dish: its rusty reflection, always the other way up ---
    beat = 0.60 + 0.40 * np.exp(-m["ph"] / 0.35)
    i = m["back"]
    rgb[i] += blob(i, -m["lobe"], m["fat"] - 0.06, c["rust"] * 0.8, c["rose"]) * (0.75 * beat * alive * max(whole, 0.0))

    # --- the snare: acid rings going back down the sides ---
    if ear.snap and beating and (not m["rings"] or m["rings"][-1] > 0.3):
        m["rings"].append(0.0)
    i = m["deep"]
    for k, at in enumerate(m["rings"]):
        gap = (1.05 - 2.2 * at) - g.z[i]
        rgb[i] += c["acid"] * (((np.abs(gap) < 0.17) * (1 - 0.6 * at)) * alive)[:, None]
    m["rings"] = [at + step / 0.9 for at in m["rings"] if at + step / 0.9 < 1][-3:]

    # --- the blob ---
    # While the beads are away a smaller heart stays behind and goes on beating
    left = 1 - whole
    if alive > 0:
        i = m["face"]
        glow = (0.55 + 0.45 * storm) * beat + 0.25 * h.level + 0.3 * home
        rgb[i] += blob(i, m["lobe"], m["fat"] + 0.30 * home - 0.13 * left, c["silver"] * 0.50, c["silver"] * 1.2) * (glow * alive)

    # --- the beads ---
    if beads and whole < 1:
        kick = 1 + 0.7 * np.exp(-m["ph"] / 0.25)
        d = m["path"]
        lag = np.where(m["level"], 0.0, 0.45)
        for k in range(3 if scene == 0 else 4):
            at = np.maximum(0, out - 1.15 * k - lag)
            gap = np.abs(d - at) / (0.15 * kick)
            hit = gap < 1
            core = (gap < 0.5)[:, None]
            rgb += np.where(core, c["silver"] * 1.1, (c["rose"], c["silver"] * 0.6)[k % 2]) * (hit * alive * (1 - whole))[:, None]
    rgb *= s.light

    # --- the nail, and the spark where it touches ---
    m["spark"] *= np.exp(-step / 0.28)
    near = 0.0 if not beating else m["way"] > 0
    aim = (0.10 + 0.25 * m["ph"] if near else 0.80) - 0.10 * h.level
    m["tip"] += (aim - m["tip"]) * (1 - np.exp(-step / 0.08))
    if whole > 0.5:
        i = m["nail"]
        y = g.y[i]
        on = y > m["tip"]
        rgb[i[(y > m["tip"] - 0.10)]] = 0.0
        rgb[i[on]] = c["rust"] * (0.9 * alive * s.hero_light)
        rgb[i[on & (y > 0.92)]] = c["spark"] * (0.5 * alive * s.hero_light)  # its flat head
        if m["spark"] > 0.05:
            rgb[i[np.abs(y - m["tip"]) < 0.05 + 0.13 * m["spark"]]] = c["spark"] * (1.2 * alive * s.hero_light)
