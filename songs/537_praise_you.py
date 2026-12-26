"""We've come a long, long way together. Two travellers, butter yellow and denim blue, walk the frame of
a folded road map in footsteps on the beat, each leaving a trail in its own colour, and whoever reaches a front
corner first waits there, glowing, for the other. The voice lights the pair of them. On the drop the map
opens like an accordion from the middle of the front, tan and gold leaves pushed wide by the bass, with every
road they walked alight at once. Later scenes are a two-coloured compass needle swinging over the front, and
the two trails wound together into one."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Praise You - Radio Edit", "artist": "Fatboy Slim", "bpm": 109.75, "seconds": 227}
SWATCHES = {"butter": "#ffd23c", "denim": "#1f4dff", "tan": "#c8793a", "gold": "#ff9d1e", "cream": "#fff0cf"}
# Two ways round that keep meeting at front corners (1, 3 left and 5, 7 right)
WALK_A = [1, 3, 7, 6, 2, 3, 7, 5, 4, 0, 1]
WALK_B = [1, 5, 7, 5, 1, 3, 1, 5, 7, 3, 1]
MEET = {1, 4, 6, 9}  # legs after which one waits for the other


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    legs = [[cube.route(a, b) for a, b in zip(w, w[1:])] for w in (WALK_A, WALK_B)]
    at = Place(cube)
    return {"hero": Hero("voice", 300, 1000), "score": Score(), "at": at, "x": x, "y": y, "z": z,
            "front": np.where(z > 0.9, 1.0, 0.0).astype(np.float32), "legs": legs, "leg": 0, "gone": np.zeros(2), "steps": 0,
            "trail": np.zeros((2, cube.n), np.float32), "hop": 0.0, "clap": 0.0, "swap": 0, "open": 0.0,
            "needle": 0.6, "aim": 0.6, "wide": 0.0, "roll": 0.0, "met": 0.0, "corner": 1}


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = float(f.dt / s.span)
    x, y, z, front = st["x"], st["y"], st["z"], st["front"]
    if f.discontinuity:
        st["trail"][:] = 0
        st.update(hop=0.0, clap=0.0, met=0.0)
    alive = float(min(1.0, 3 * f.energy))
    storm, drive = float(s.storm), float(s.drive)
    hold = float(np.clip(1 - s.togo / 8, 0, 1)) if s.togo < 8 else 0.0
    scene = (s.scene + (1 if s.drops >= 2 else 0)) % 4 if storm > 0.5 else -1
    st["roll"] += beats

    # --- walking: a footstep on every beat, two steps to an edge --------------------------------
    if ear.beat:
        st["steps"] += 1
        st["hop"] = 1.0
        stride = 0.5 if drive > 0.45 else 0.25
        st["gone"] += stride * np.array([1.0, 0.75 if st["leg"] in MEET else 1.0])  # denim dawdles
        if st["gone"].min() >= 0.99:
            if st["leg"] in MEET:
                st["met"], st["corner"] = 1.0, WALK_A[st["leg"] + 1]
            st["leg"] = (st["leg"] + 1) % 10
            st["gone"][:] = 0
    st["hop"] *= float(np.exp(-beats / 0.5))
    st["met"] *= float(np.exp(-beats / 2.5))
    if ear.snap:
        st["clap"], st["swap"] = 1.0, st["swap"] + 1
    st["clap"] *= float(np.exp(-beats / 0.45))

    fade = float(np.exp(-beats / (7 if storm > 0.5 else 8 if drive > 0.3 else 20)))
    st["trail"] *= fade
    pair = np.zeros((2, len(x)), np.float32)
    for k in (0, 1):
        idx, along = st["legs"][k][st["leg"]]
        g = float(min(1.0, st["gone"][k]))
        was = max(0.0, g - 0.5)
        path = st["trail"][k]
        if g > 0:  # a new trail goes over whatever was there
            st["trail"][1 - k][idx[along <= g + 0.02]] = 0
            path[idx[along <= g + 0.02]] = 0.85
        here = (along > was - 0.02) & (along <= g + 0.04) if g > 0 else along < 0.10
        big = 0.13 + 0.05 * st["hop"]
        pair[k][idx] = np.maximum((np.abs(along - g) < big), here * st["hop"] * 0.8)

    # --- the map: leaves that fan out from the middle of the front ------------------------------
    if s.drop:
        st["open"] = 0.0
        st["trail"][0] = 0.95 * (x < 0) * front  # every road at once, one half each
        st["trail"][1] = 0.95 * (x >= 0) * front
        st["aim"] += 1.7
    opened = 1.0 if storm > 0.5 else 0.42 if drive > 0.45 else 0.16
    opened *= 1 - 0.8 * hold
    st["open"] += (opened - st["open"]) * (1 - float(np.exp(-beats / (0.7 if storm > 0.5 else 2.5))))
    st["wide"] += (float(ear.rumble) - st["wide"]) * (1 - float(np.exp(-beats / 0.25)))
    reach = 1.45 * st["open"]
    leaf = 0.24 + 0.40 * st["open"] * (0.75 + 0.45 * st["wide"])  # the width of one fold, breathing with the bass
    down = np.abs(x) + 0.10 * np.where(y > 0, 1, -1) * st["wide"]  # the folds lean, so it looks creased
    fold = down / leaf
    side = (np.floor(fold).astype(int) + st["swap"]) % 2  # the clap turns the other leaves to the light
    crease = np.abs(fold - np.round(fold)) * leaf < 0.025
    on_map = (np.abs(x) < reach) * front
    if scene in (-1, 0, 3):
        full = 0.95 if scene == 0 else 0.70 if scene == 3 else 0.30
        lit = on_map * ((0.28 if storm > 0.5 else 0.0) + (0.72 if storm > 0.5 else 1.0) * side) * full * (0.7 + 0.3 * st["wide"] + 0.35 * st["clap"])
        rgb += (c["tan"] + (c["gold"] - c["tan"]) * (storm * side)[:, None]) * (lit * alive * (0.35 + 0.65 * drive))[:, None]
        rgb += c["cream"] * (on_map * crease * alive * (0.15 + 0.40 * drive))[:, None]

    if scene == 1:  # a compass over the front: one end butter, one end denim, swinging to a new heading
        if ear.beat and st["steps"] % 2 == 0:
            st["aim"] += (0.9, -0.5, 1.3, 0.4)[st["steps"] // 2 % 4]
        st["needle"] += (st["aim"] - st["needle"]) * (1 - float(np.exp(-beats / 0.35)))
        a = st["needle"]
        ahead = x * np.cos(a) + y * np.sin(a)
        off = np.abs(-x * np.sin(a) + y * np.cos(a))
        needle = (off < 0.22 + 0.40 * (1.9 - np.abs(ahead)).clip(0, 1) * 0.6 + 0.10 * st["hop"]) * front
        rgb += c["butter"] * (needle * (ahead > 0) * 0.85 * alive)[:, None]
        rgb += c["denim"] * (needle * (ahead <= 0) * 1.0 * alive)[:, None]
        ticks = (np.sin(np.arctan2(y, x) * 16) > 0.72) * front
        rgb += c["gold"] * (ticks * (0.30 + 0.6 * st["clap"]) * alive)[:, None]
    if scene == 2:  # side by side: two trails wound into one and moving as one
        turn = np.sin(2.6 * (x + y) + 1.5 * z - np.pi / 4 * (st["roll"] // 1 + min(1.0, (st["roll"] % 1) * 3)) * 2)
        thick = 0.25 + 0.55 * st["wide"]
        rgb += c["butter"] * ((turn > 1 - thick - 0.15) * front * 0.85 * alive)[:, None]
        rgb += c["denim"] * ((turn < -1 + thick + 0.15) * front * 1.0 * alive)[:, None]

    # --- the roads they've walked, in dashes that step along on the clap --------------------------
    dash = np.sin(8.5 * (x + y + z) + np.pi / 2 * st["swap"]) > -0.25
    glow = (0.32 + 0.30 * drive + 0.25 * st["clap"]) * alive * (1 - 0.75 * hold) * (0.45 if scene in (1, 2) else 0.8 if scene >= 0 else 1.0)
    a, b = st["trail"] * glow * dash
    rgb *= (1 - np.clip((a + b) * 5, 0, 1))[:, None]
    rgb += c["butter"] * a[:, None] + c["denim"] * (b * 1.5)[:, None]

    # The kick is a footfall: the floor in front jumps, left foot, right foot
    foot = np.abs(x - (0.62 if st["steps"] % 2 else -0.62)) < 0.42
    rgb += c["gold"] * (foot * (y < -1.0) * front * (0.9 * st["hop"] * drive * alive * (1 - hold)))[:, None]
    rgb *= float(s.light)

    # --- the two of them, last, brightest when they're sung about ---------------------------------
    lamp = float(s.hero_light) * alive * (0.60 + 0.55 * float(h.level))
    both = np.clip(pair.max(axis=0), 0, 1)
    rgb *= (1 - 0.9 * both)[:, None]
    rgb += c["butter"] * (pair[0] * lamp)[:, None] + c["denim"] * (pair[1] * lamp * 1.15)[:, None]
    rgb += c["cream"] * (pair[0] * pair[1] * 0.2 * lamp)[:, None]
    if st["met"] > 0.02:  # together at a corner: it blooms and spreads down both roads
        gap = np.sqrt(((f.cube.xyz - f.cube.corner_xyz[st["corner"]]) ** 2).sum(axis=1))
        rgb += c["cream"] * ((gap < 0.35 + 0.9 * (1 - st["met"])) * st["met"] * 0.55 * lamp * (0.4 + 0.6 * dash))[:, None]
