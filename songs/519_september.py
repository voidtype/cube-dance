"""The twenty-first night of September in a garden pergola. The front posts and top rail carry twenty-one amber
lamps, and one more comes on each bar until all twenty-one are up and the count starts again. The horns make the lamps
jump out white-hot, odd and even lamps swap on the beat, and russet leaves tumble slowly down the posts.
Before each chorus a grey lid of cloud shuts over the top and mutes the lamps. On the chorus it splits down the
middle, both halves slide outward, down the posts and away, and there is a copper harvest moon along the whole top.
It goes through its phases while the lamps count a beat at a time and dance floor tiles swap underneath."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "September", "artist": "Earth, Wind & Fire", "bpm": 126.67, "seconds": 215}
SWATCHES = {"amber": "#ff9a1e", "horn": "#fff0c4", "russet": "#b32a08", "gold": "#e88a10", "cloud": "#8794a8",
            "copper": "#ff5a22", "dusk": "#241a4a"}
NIGHT = 21
LEAVES = 6


def setup(cube):
    g = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (g.x, g.y, g.z))
    top, floor = y > 0.78, y < -0.78
    # along the pergola: up the left post, over the top, down the right post, 0 to 3
    along = np.where(top, 1 + (x + 1) / 2, np.where(x < 0, (y + 1) / 1.78, 2 + (0.78 - y) / 1.78 * 0.999))
    along = np.clip(along, 0, 2.999)
    lamp = (along * NIGHT / 3).astype(int)
    middle = np.abs(along * NIGHT / 3 % 1.0 - 0.5)
    arch = ~floor | (np.abs(x) > 0.78)
    faces = np.where(z > 0.7, 1.0, np.where(z < -0.7, 0.24, 0.0)) * arch
    glass = (np.clip((0.33 - middle) * 14, 0, 1) * faces).astype(np.float32)
    # how far the split lid has to slide: out along the top, then down
    slide = np.where(top, np.abs(x), 1 + (1 - y)).astype(np.float32)
    tile = np.floor((x + 1) * 2.999).astype(int) + np.floor((z + 1) * 2.999).astype(int)
    # leaves live near the posts, where there's frame to catch them
    rng = cube.rng
    home = np.array([0, 1, 0, 1, 2, 3])
    px, pz = np.array([-0.93, 0.93, -0.93, 0.93])[home], np.array([0.93, 0.93, -0.93, -0.93])[home]
    # only the lights a leaf can reach: x, y and which ones
    plots = []
    for a, b in zip(px, pz):
        idx = np.flatnonzero((np.abs(x - a) < 0.95) & (z * b > 0.5))
        plots.append((idx, x[idx], y[idx]))
    return {"hero": Hero("stab", 350, 2000), "score": Score(), "at": g, "x": x, "y": y, "z": z, "top": top.astype(np.float32), "roof": top,
            "floor": (floor & (z > 0.7)).astype(np.float32), "lamp": lamp, "glass": glass, "slide": slide, "tile": tile,
            "moonlit": np.where(z > 0.7, 1.0, np.where(z > 0.2, 0.5, 0.1)).astype(np.float32), "near": np.where(z > 0.7, 1.0, 0.45).astype(np.float32),
            "px": px, "plots": plots, "fall": np.arange(LEAVES) / LEAVES * 1.0 + 0.04 * rng.random(LEAVES),
            "pace": 0.8 + 0.4 * rng.random(LEAVES), "turn": rng.random(LEAVES) * 6.28,
            "count": 1.0, "beat": 0, "kick": 0.0, "clap": 0.0, "hot": np.zeros(NIGHT, np.float32), "hop": 0,
            "all": 9.0, "open": 9.0, "shut": 0.0, "moon": 0.0, "clock": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    s_level = float(h.level)
    ear, x, y, z = s.ear, st["x"], st["y"], st["z"]
    beats = f.dt / s.span
    if f.discontinuity:
        st["hot"][:] = 0
        st["open"], st["shut"], st["count"], st["all"] = 9.0, 0.0, 1.0, 9.0
    alive = min(1.0, 3 * f.energy)
    storm, drive = float(s.storm), float(s.drive)
    party = storm > 0.6
    if s.drop:
        st["open"], st["clock"] = 0.0, 0.0
    st["open"] += beats
    st["clock"] += beats
    st["all"] += beats
    st["kick"] = 1.0 if ear.beat else float(st["kick"] * np.exp(-beats / 0.45))
    st["clap"] = 1.0 if ear.snap else float(st["clap"] * np.exp(-beats / 0.4))
    st["beat"] += int(ear.beat)
    pulse = st["kick"] * drive

    # --- the count to twenty-one ---
    if f.energy > 0.05:
        st["count"] += beats / (1 if party else 4)
    if st["count"] >= NIGHT + 1:
        st["count"], st["all"] = 1.0, 0.0
    count = min(NIGHT, int(st["count"]))
    numbers = np.arange(NIGHT)
    up = (numbers < count).astype(np.float32)
    newest = numbers == count - 1

    # --- the lid shuts before a chorus ---
    shut = float(np.clip(1.25 - s.togo / 14, 0, 1)) if s.togo < 18 else 0.0
    st["shut"] += (shut - st["shut"]) * (1 - np.exp(-beats / 0.4))
    shut = float(st["shut"]) if st["open"] > 5 else 0.0

    # --- dusk and the leaves ---
    rgb += c["dusk"] * ((st["top"] * 0.5 + 0.12) * alive * 0.35)[:, None]
    st["fall"] += beats * st["pace"] * (0.05 + 0.03 * drive + 0.03 * storm)
    st["turn"] += beats * st["pace"] * (0.35 + 0.35 * drive)
    # --- tiles on the floor ---
    step = ((st["tile"] + st["beat"]) % 2 == 0) * st["floor"]
    rgb += c["russet"] * (step * (0.25 + 0.75 * st["kick"]) * drive * (0.5 + 0.5 * storm) * (1 - 0.8 * shut))[:, None]

    # --- the harvest moon behind the lid ---
    gone = st["open"] * 0.85  # where the split has got to
    if storm > 0.02:
        phase = float(np.sin(st["clock"] * np.pi / 16))
        turn = -1 if s.scene % 2 else 1
        edge = -1.3 + 1.5 * phase * phase  # full, down to under half, and full again
        face = np.clip((turn * x - edge) * 14, 0, 1) * np.clip((gone - st["slide"]) * 14, 0, 1)
        sky = st["roof"] | (y > 0.78 - 0.45 * (s.scene % 4 >= 2))
        rgb += c["copper"] * (face * sky * storm * (0.60 + 0.40 * pulse) * st["moonlit"] * alive)[:, None]

    # --- the lamps, and the horns in them ---
    if h.note:
        st["hop"] = (st["hop"] + 5) % NIGHT
        pick = (st["hop"] + np.array([0, 1, 7, 8, 14, 15] if party else [0, 7, 14])) % NIGHT
        st["hot"][pick] = 1.0
    st["hot"] *= float(np.exp(-beats / (0.35 + 0.5 * s_level)))
    swap = ((numbers + st["beat"]) % 2 == 0) * st["kick"] * drive
    glow = up * (0.42 + 0.5 * swap) + 0.05
    glow = np.where(newest, 0.75 + 0.25 * np.cos(2 * np.pi * (st["count"] % 1.0)), glow)
    glow = glow.astype(np.float32)
    full = float(np.exp(-st["all"] / 2.0)) if st["all"] < 8 else 0.0
    glow = np.maximum(glow, full)
    glass = st["glass"] * (1 - storm * st["top"])  # the moon takes the top over
    level = (glass * glow.astype(np.float32)[st["lamp"]]) * alive * (1 - 0.75 * shut)
    hot = np.maximum(glass, 0.8 * st["glass"] * storm) * st["hot"][st["lamp"]] * (0.65 + 0.35 * s_level) * (1 - 0.6 * shut)
    hot = np.maximum(hot, glass * full * 0.7)
    rgb *= (1 - 0.8 * np.minimum(1, level + hot))[:, None]
    rgb += c["amber"] * (level * (1 - hot))[:, None]

    # leaves pass in front of the lamps
    for i, (idx, lx, ly) in enumerate(st["plots"]):
        way = float(st["fall"][i] % 1.0)
        sway = float(np.sin(way * 14 + i))
        inward = -1.0 if st["px"][i] > 0 else 1.0
        u, v = lx - float(st["px"][i] + inward * (0.15 + 0.2 * sway)), ly - (1.3 - 2.6 * way)
        a = float(st["turn"][i] + 0.8 * sway)
        ca, sa = float(np.cos(a)), float(np.sin(a))
        leaf = np.clip((1 - np.abs(u * ca + v * sa) / 0.44 - np.abs(v * ca - u * sa) / 0.21) * 6, 0, 1)
        shade = c["gold"] if i % 3 == 0 else c["russet"]
        bright = (0.75 + 0.45 * st["clap"] * drive) * alive * (1 - 0.6 * shut) * (1.0 if i < 4 else 0.5)
        rgb[idx] = rgb[idx] * (1 - leaf)[:, None] + shade * (leaf * bright)[:, None]
        hot[idx] *= 1 - leaf

    # --- the lid itself: shut, or split and sliding away ---
    if shut > 0.01:
        grey = st["top"] * (np.abs(x) > 1.05 * (1 - shut))
        rgb *= (1 - 0.85 * grey)[:, None]
        rgb += c["cloud"] * (grey * (0.22 * alive))[:, None]
    if st["open"] < 5.5:
        lid = np.clip((st["slide"] - gone) * 14, 0, 1) * np.clip((gone + 1.05 - st["slide"]) * 14, 0, 1)
        rgb *= (1 - lid)[:, None]
        rgb += c["cloud"] * (lid * 0.75)[:, None]
        lip = np.clip(1.5 - np.abs(st["slide"] - gone) / 0.08, 0, 1)
        rgb += c["horn"] * lip[:, None]
    rgb *= s.light
    rgb += c["horn"] * (hot * alive * s.hero_light)[:, None]
