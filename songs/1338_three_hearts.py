"""An octopus has three hearts: a big garnet one in the middle of the top front edge and a small one half way down each front
post, all knocking in their own time inside a see-through body. Every knock pushes a mauve ring of blood out along the frame,
and pale suckers open down the arms as she sings. Before the drop the three drift into step. Then they land as one: each kick
sends a scarlet blush out from all three over white skin, and the snare pops every sucker open. Later the arms curl, winding
bands up one post and down the next, and then it jets: the blush is sucked back in from the far ends to the hearts."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Heartbeat Loud - Andy C VIP", "artist": "Andy C, Fiora", "bpm": 174.0, "seconds": 249}
SWATCHES = {"garnet": "#c4062c", "scarlet": "#ff1c08", "skin": "#f3e6ff", "blood": "#8c4dff", "blush": "#ff7a78"}
PACE = np.array([0.5, 0.39, 0.61])  # knocks a beat, while each heart keeps its own time


def setup(cube):
    g = Place(cube)
    x, y, z = (np.asarray(v, np.float32) for v in (g.x, g.y, g.z))
    ax, ay = np.abs(x), np.abs(y)
    back = 1 - z
    # Distance along the frame from each heart, one edge is 2
    big = np.where(y < -0.70, 4 - ax, ax + (1 - y)) + back
    over = np.where(ay > 0.70, 1.0, ay)
    left, right = over + (1 + x) + back, over + (1 - x) + back
    post = (ax > 0.70) & (np.abs(z) > 0.70)
    along = np.where(post, y, np.where(ax > 0.70, z, x))
    cell = along * 5.0
    f32 = lambda v: np.asarray(v, np.float32)
    return {"hero": Hero("voice", 280, 1300), "score": Score(), "far": f32(np.stack((big, left, right))), "near": f32(np.minimum(np.minimum(big, left), right)),
            "sucker": f32(np.abs(cell % 1 - 0.5)), "num": np.floor(cell), "post": post, "x": x, "y": y, "z": z,
            "turn": f32(np.where((x > 0) ^ (z > 0), 1.0, -1.0)), "phase": np.array([0.0, 0.35, 0.7]), "age": np.full(3, 9.0), "rings": [],
            "blush": [], "snare": 0.0, "k_gap": 9.0, "s_gap": 9.0, "reach": 0.0, "curl": 0.0, "blood": 0.0}


def knock(age):
    """Lub-dub: a hard knock and a softer one a third of a beat after it."""
    return np.exp(-age / 0.22) + 0.7 * np.where(age > 0.34, np.exp(-(age - 0.34) / 0.25), 0)


def render(f, rgb):
    q, c = f.state, f.colour
    h = q["hero"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        q.update(rings=[], blush=[])
        q["age"][:] = 9.0
    alive = min(1.0, 4 * f.energy)
    q["k_gap"] += beats
    q["s_gap"] += beats
    kick = bool((ear.kick or ear.beat and s.drive > 0.3) and q["k_gap"] > 1.6 or s.drop)
    if kick:
        q["k_gap"] = 0.0
    if ear.snap and q["s_gap"] > 1.6:
        q["snare"], q["s_gap"] = 1.0, 0.0
    else:
        q["snare"] *= np.exp(-beats / 0.5)
    snare = q["snare"]
    storm = float(np.clip((s.storm - 0.42) / 0.1, 0, 1))
    build = float(np.clip((s.togo - 0.5) / 8, 0, 1)) if s.togo < 8.5 else 1.0

    # --- three hearts, each in its own time until the drop pulls them together
    q["age"] += beats
    if storm > 0.5:
        go = np.full(3, kick)
        q["phase"][:] = 0.0
    else:
        near = float(np.clip(1 - s.togo / 24, 0, 1))
        q["phase"] += beats * (PACE + (0.5 - PACE) * near)
        if kick:  # the big one takes the kick, and tugs the others along
            q["phase"][0] = np.ceil(q["phase"][0])
            q["phase"][1:] += (np.round(q["phase"][1:]) - q["phase"][1:]) * near * 0.6
        go = np.floor(q["phase"]) > np.floor(q["phase"] - beats * 0.6 - 1e-6)
        go = go & (q["age"] > 0.9)
    for i in np.flatnonzero(go):
        q["age"][i] = 0.0
        if storm < 0.99:
            q["rings"].append([0.0, i])
    beat = np.minimum(knock(q["age"]), 1.2)
    far, y = q["far"], q["y"]

    # --- the see-through body
    q["reach"] = q["reach"] + beats * (0.25 + 0.5 * s.drive) + 0.35 * h.note
    if storm < 0.99:
        q["rings"] = [[r + beats * (1.1 + 0.9 * s.drive), i] for r, i in q["rings"][-9:] if r < 4.5]
        blood = np.zeros_like(y)
        for r, i in q["rings"]:
            d = r - far[i]
            blood = np.maximum(blood, ((d > 0) & (d < (0.26 if i else 0.40))) * (1 - 0.14 * r))
        rgb += c["blood"] * (blood * (q["z"] > -0.7) * (0.4 + 0.6 * build) * (1 - storm) * alive)[:, None]
        # suckers open one after another down the arms, more of them with the voice
        wave = (q["num"] * q["turn"] * 0.25 + q["reach"] * 0.5) % 1
        wide = 0.10 + 0.13 * h.level + 0.12 * snare * s.drive
        open_ = (q["sucker"] < wide) & (wave < 0.30 + 0.25 * s.drive) & (q["z"] > 0.68)
        rgb += c["skin"] * (open_ * (0.35 + 0.45 * h.level + 0.2 * snare) * build * (1 - storm) * alive * s.hero_light)[:, None]

    # --- one heartbeat: white skin blushing scarlet
    if storm > 0.01:
        on, kind = storm * alive, (s.scene + max(0, s.drops - 1)) % 3
        if kick:
            q["blush"] = q["blush"][-2:] + [0.0]
        q["blush"] = [b + beats * 1.5 for b in q["blush"] if b < 4.2]
        q["curl"] += beats * (0.25 + 0.35 * ear.rumble)
        skin = (q["sucker"] < 0.12 + 0.07 * ear.rumble + 0.10 * snare) & ((q["num"] % 2 == 0) | (snare > 0.35)) & (q["z"] > -0.6)
        rgb += c["skin"] * (skin * (0.45 + 0.5 * snare) * on)[:, None]
        near = q["near"]
        if kind == 2:  # it jets: drawn in from the far ends to the hearts
            near = 3.4 - near
        if kind == 1:  # arms winding up one post and down the next
            band = (y * 0.8 + 0.5 * np.arctan2(q["x"], q["z"]) / np.pi + q["turn"] * q["curl"]) % 1
            arm = (band < 0.30) & (q["post"] | (np.abs(y) > 0.70))
            rgb *= (1 - arm * on)[:, None]
            rgb += (c["scarlet"] * 0.85 * (band < 0.22)[:, None] + c["blush"] * 0.7 * (band >= 0.22)[:, None]) * (arm * on)[:, None]
        for b in q["blush"]:
            d = b - near
            m = ((d > 0) & (d < (0.45 if kind == 1 else 0.62))) * on * (1 - 0.12 * b)
            tint = np.clip(d / 0.9, 0, 1)[:, None]
            rgb *= (1 - m)[:, None]
            rgb += (c["scarlet"] + (c["blush"] - c["scarlet"]) * tint * 0.7) * m[:, None]
    rgb *= s.light

    # --- the hearts, always on top
    size = np.array([0.42, 0.22, 0.22]) + np.array([0.42, 0.24, 0.24]) * beat * (0.6 + 0.4 * build)
    shine = s.hero_light * alive
    for i in range(3):
        m = np.clip((size[i] - far[i] + (1 - q["z"])) / 0.04, 0, 1) * (q["z"] > 0.68)
        m = m * shine
        hot = min(1.0, beat[i])
        rgb *= (1 - m)[:, None]
        rgb += (c["garnet"] * (0.55 + 0.45 * hot) + (c["scarlet"] - c["garnet"] + 0.25) * hot * 0.6).clip(0, 1) * m[:, None]
