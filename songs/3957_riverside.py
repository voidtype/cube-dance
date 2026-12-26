"""A punt race between two banks. Bulrushes stand up the posts on the left and right, and two flat boats, one butter
yellow at the front and one oxblood at the back, are shoved along the floor by tall poles that plant on the kick and lean
as the boat slides on. Lead notes shove the yellow boat, claps the red one. In the breakdown
the boats drift among ripples and winking duckweed. At the drop a pole sticks in the mud: it stays bolt upright at the
bank with the punter kicking on top, while his boat glides out from under him and rams the far bank in a spray of
duckweed, and then he slides down and goes in. Later the boats joust in midstream, and at the second drop
both punters are left hanging at once."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Riverside - Original Mix", "artist": "Sidney Samson", "bpm": 126.0, "seconds": 321}
SWATCHES = {"butter": "#ffc51f", "oxblood": "#c20a1c", "olive": "#59640a", "rush": "#8f3f08",
            "weed": "#74e010", "pole": "#fff0d2"}
# bank and side of the river where a pole sticks, one after another
STUCK = ((1, 1), (-1, -1), (-1, 1), (1, -1))


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.up, at.z))
    rng = cube.rng
    runs = len(cube.runs)
    tall, there = rng.uniform(0.34, 0.84, runs)[at.run], rng.random(runs)[at.run]
    cell = np.floor(cube.xyz / 0.10).astype(int)  # duckweed comes in clumps
    clump = (np.sin(cell @ np.array([12.99, 78.23, 37.72])) * 43758.5) % 1.0
    reeds = np.flatnonzero(at.post)
    boats = []
    for side in (1, -1):  # the front of the river, then the back
        water = np.flatnonzero((y < 0.16) & (z * side > 0.68))
        half = np.flatnonzero(z * side > 0.68)
        boats.append((water, x[water], y[water], half, x[half], y[half]))
    posts = {(b, s): np.flatnonzero((x * b > 0.68) & (z * s > 0.68)) for b in (1, -1) for s in (1, -1)}
    return {"hero": Hero("lead", 600, 1500), "score": Score(), "x": x, "y": y, "z": z, "clump": clump.astype(np.float32),
            "reeds": (reeds, y[reeds], tall[reeds].astype(np.float32), there[reeds].astype(np.float32), x[reeds]),
            "boats": boats, "posts": posts, "low": np.flatnonzero(y < 0.16),
            "pos": np.array([-0.70, 0.70]), "go": np.array([1.0, -1.0]), "speed": np.zeros(2), "foot": np.array([-0.8, 0.8]),
            "splash": [], "ripple": [], "clock": 0.0, "shake": 0.0, "side": 1.0, "flash": 0.0, "last": 99.0, "sway": 0.0,
            "rock": np.zeros(2)}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["splash"].clear(), st["ripple"].clear()
        st.update(clock=0.0, last=99.0)
    alive = 0.35 + 0.65 * min(1.0, 3 * f.energy)
    paints = (c["butter"], c["oxblood"])
    pos, go, speed, foot = st["pos"], st["go"], st["speed"], st["foot"]

    st["clock"] += beats
    if s.drop:
        st["clock"], st["last"] = 0.0, 99.0
        st["splash"].clear()
    elif ear.beat:
        st["clock"] += 0.4 * (round(st["clock"]) - st["clock"])
    t = st["clock"]
    party = s.storm > 0.45
    act = (s.scene + (3 if s.drops % 2 == 0 else 0)) % 4 if party else -1  # 0 stuck, 1 race, 2 joust, 3 both stuck
    st["shake"] *= np.exp(-beats / 0.7)
    st["flash"] *= np.exp(-beats / 0.3)
    st["rock"] *= np.exp(-beats / 0.8)
    st["sway"] += beats * (0.5 + 0.5 * s.drive)
    if h.note:
        st["flash"], st["side"] = 1.0, -st["side"]
        if s.drive < 0.5:
            st["ripple"] = st["ripple"][-3:] + [[0.0, float(pos[0]), 0]]

    def splash(bank, side, height=0.0):
        st["splash"] = st["splash"][-2:] + [[0.0, bank, height, side]]
        st["shake"] = 1.0

    def boat(n, where, long, much, wake=0.0):
        """A flat hull: longer along the top than the bottom, with its wake behind."""
        idx, bx, by = st["boats"][n][:3]
        d = bx - where
        hull = np.clip((long * np.where(by > 0.07, 1.0, 0.68) - np.abs(d)) * 60, 0, 1)
        if abs(wake) > 0.05:
            back = -d * np.sign(wake)
            hull = np.maximum(hull, np.clip(1 - back / (0.9 * min(1.0, abs(wake))), 0, 1) * (back > 0) * (by < 0.07) * 0.45)
        rgb[idx] += paints[n] * (hull * much)[:, None]

    def pole(n, low, high, much, thick=0.045):
        """A straight pole from the mud to the punter's hands, seen where the frame crosses it."""
        idx, px, py = st["boats"][n][3:]
        line = np.clip(1.5 - np.abs(px - low - (high - low) * py) / thick, 0, 1)
        lit = np.flatnonzero(line > 0.01)
        rgb[idx[lit]] += (0.35 * paints[n] + 0.65 * c["pole"]) * (line[lit] * much)[:, None]

    # --- the banks: bulrushes, each strip with its own height and a brown head -------------------------
    idx, ry, tall, there, rx = st["reeds"]
    many = 0.55 if party else 0.42 if s.drive < 0.5 else min(0.55, 0.20 + 0.10 * (s.opened // 32))
    bend = 0.035 * np.sin(st["sway"] * 1.3 + 9 * there) + 0.11 * st["shake"] * np.sin(9 * t + 20 * there)
    top = tall + bend
    out = there < many
    stalk = (ry < top - 0.10) * out
    head = (ry > top - 0.075) * (ry < top + 0.02) * out
    rgb[idx] += c["olive"] * (stalk * alive * (0.50 + 0.25 * ear.thump * s.drive))[:, None]
    rgb[idx] += c["rush"] * (head * alive * 0.95)[:, None]

    if act in (0, 3):
        # --- stuck in the mud, every eight beats at another spot ----------------------------------------
        k = t % 8
        turn = int(t // 8) % 4
        spots = [STUCK[turn]] if act == 0 else [STUCK[turn], (-STUCK[turn][0], -STUCK[turn][1])]
        glide = min(1.0, k / 2.5)
        glide = glide * glide * (3 - 2 * glide) * 0.5 + glide * 0.5
        if k >= 2.5 > st["last"]:
            for bank, side in spots:
                splash(-bank, side)
        st["last"] = k
        slide = min(1.0, max(0.0, (k - 5.0) / 2.6)) ** 2
        for bank, side in spots:
            n = 0 if side > 0 else 1
            bump = 0.10 * np.exp(-(k - 2.5) / 0.8) * abs(np.sin(4 * (k - 2.5))) if k > 2.5 else 0.0
            boat(n, bank * (0.72 - 1.44 * glide + bump), 0.30, alive * 1.05, -bank * (glide < 1) * 1.0)
            pos[n], go[n], speed[n] = -bank * 0.70, bank, 0.0
            foot[n] = pos[n]
            post = st["posts"][bank, side]
            px, py, pz = st["x"][post], st["y"][post], st["z"][post]
            # bolt upright, twanging from side to side with every note
            lean = 0.06 * st["side"] * st["flash"] * py
            stick = np.abs(np.abs(px) - 0.86 + lean) < 0.115 if k > 0.15 else np.abs(px) > 0
            rgb[post] += c["pole"] * (stick * (py > 0.02) * alive * (0.60 + 0.30 * ear.thump * (k < 5)))[:, None]
            # the punter: a fat block at the top, that ends up in the river
            high = 0.90 - 0.86 * slide
            man = np.abs(py - high) < 0.085
            rgb[post] *= (1 - man)[:, None]
            rgb[post] += paints[n] * (man * alive * 1.2)[:, None] + c["pole"] * (man * st["flash"] * 0.6 * alive)[:, None]
            # his legs kick out along the two rails beside him
            if slide < 0.05:
                near = (np.abs(st["y"] - 0.94) < 0.07) & (st["x"] * bank > 0.1) & (st["z"] * side > 0.1)
                legs = np.flatnonzero(near)
                along_x, along_z = 1 - st["x"][legs] * bank, 1 - st["z"][legs] * side
                kick = 0.30 + 0.32 * (0.4 * h.level + 0.6 * st["flash"])
                left = (along_x > 0.28) & (along_x < 0.28 + kick * (st["side"] > 0)) & (along_z < 0.3)
                right = (along_z > 0.28) & (along_z < 0.28 + kick * (st["side"] < 0)) & (along_x < 0.3)
                rgb[legs] += paints[n] * ((left | right) * alive)[:, None]
        if act == 0:  # the other boat sculls by without a care
            n = 1 if spots[0][1] > 0 else 0
            drift = 0.62 * np.sin(2 * np.pi * t / 16)
            boat(n, drift, 0.17, alive * 0.55)
    elif act == 2:
        # --- a joust: from opposite banks, into each other in midstream, every four beats -----------------
        k = t % 4
        rush = (min(1.0, k / 2.0)) ** 2
        gap = 0.70 - 0.58 * rush if k < 2 else 0.12 + 0.58 * (1 - np.exp(-(k - 2) / 0.6))
        if k >= 2 > st["last"]:
            splash(0.0, 1)
            st["splash"].append([0.0, 0.0, 0.0, -1])
        st["last"] = k
        swap = 1 if int(t // 16) % 2 else -1
        for n in (0, 1):
            here = gap * (swap if n else -swap)
            boat(n, here, 0.26, alive, -np.sign(here) * (k < 2))
            lance = -np.sign(here) * 0.45 * rush * (k < 2)  # the poles come down like lances
            pole(n, here, here + lance, alive * (0.8 + 0.4 * st["flash"]), 0.07)
            pos[n], go[n], speed[n], foot[n] = here, -np.sign(here), 0.0, here
    else:
        # --- the race -------------------------------------------------------------------------------------
        fast = 1.5 if party else 1.0
        plant = ear.beat and s.drive > 0.4
        for n in (0, 1):
            if plant and ear.beats % 2 == n:
                speed[n] += 0.27 * fast
                foot[n] = pos[n] - 0.10 * go[n]
            if s.drive > 0.4 and (h.note if n == 0 else ear.snap):
                speed[n] += 0.05
            speed[n] = min(speed[n], 0.9) * np.exp(-beats / 1.1)
            pos[n] += go[n] * beats * (speed[n] + 0.035)
            if pos[n] * go[n] > 0.72:  # touched the bank: turn round
                pos[n], go[n] = 0.72 * go[n], -go[n]
                if party:
                    splash(-go[n], 1 if n == 0 else -1)
                st["shake"], st["rock"][n], speed[n] = max(st["shake"], 0.6), 1.0, 0.0
                foot[n] = pos[n]
            if n == 1 and not s.drops and s.opened < 32 and s.drive > 0.4:
                continue  # the first eight bars there's only the yellow boat
            lit = alive * (0.95 if party else 0.75) * (0.7 if s.drive < 0.5 else 1.0)
            boat(n, pos[n] + 0.03 * st["rock"][n] * np.sin(8 * t), 0.24 if party else 0.20, lit, go[n] * speed[n] * 1.5)
            if s.drive > 0.4:  # its foot stays where it was planted, its top goes on with the boat
                bright = 0.75 + (0.55 * st["flash"] if n == 0 else 0.45 * ear.crack)
                pole(n, foot[n], pos[n] + 0.16 * go[n], alive * bright, 0.065)
        if s.drive < 0.5:  # duckweed winks on still water
            low = st["low"]
            wink = np.sin(0.8 * t + 40 * st["clump"][low]) > 0.55
            rgb[low] += c["weed"] * ((st["clump"][low] > 0.72) * wink * alive * 0.38 * min(1.0, s.calm / 6))[:, None]

    # --- rings on the water, one for each note ------------------------------------------------------------
    for ring in st["ripple"]:
        ring[0] += beats
        idx, bx, by = st["boats"][ring[2]][:3]
        d = np.abs(np.abs(bx - ring[1]) - 0.22 - 0.30 * ring[0])
        rgb[idx] += c["pole"] * (np.clip(1.5 - d * 28, 0, 1) * np.exp(-ring[0] / 1.6) * alive * 0.8)[:, None]
    st["ripple"] = [r for r in st["ripple"] if r[0] < 5]

    # --- the spray: clumps of duckweed thrown up from the bank, then falling back ---------------------------
    for one in st["splash"]:
        one[0] += beats
        age = one[0]
        fall = st["y"] * 2 - one[2] + 0.10 * age * age
        away = np.sqrt(np.square(st["x"] - one[1]) + np.square(fall) + np.square(0.8 * (st["z"] - one[3])))
        shell = 2.0 * (1 - np.exp(-age / 0.9))
        wet = np.flatnonzero((np.abs(away - shell * (0.55 + 0.45 * st["clump"])) < 0.24) & (st["clump"] > 0.42))
        rgb[wet] += c["weed"] * float(np.exp(-age / 1.7) * alive)
    st["splash"] = [o for o in st["splash"] if o[0] < 5]
    rgb *= max(s.light, 0.6 * s.hero_light)
