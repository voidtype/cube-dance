"""The chemist's bicycle ride home. Two spoked wheels fill opposite sides of the frame: violet spokes, and a
mustard rim seen as eight dots where the circle cuts the square. First one wheel, perfectly round, then both,
then the rims go egg-shaped, then they start to breathe.

At the drop the spokes swell and bend into spirals from one wheel to the other while the road, all dashes,
peels off the floor and rolls up over the top. Scenes after it: spirals, the road going over and over,
wheels with three and five spokes cancelling where they meet, and spokes that melt and drip down the posts.
Each drop sends the bicycle the other way; the second turns it side on and the third swaps the two colours.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "LSD", "artist": "Document One", "bpm": 175, "seconds": 252}
SWATCHES = {"violet": "#6a12ff", "mustard": "#e8a400", "rose": "#ffd9ea"}
KNOBS = {"warp": Knob(1.0, 0, 1.6), "speed": Knob(1.0, 0.3, 2.0)}


def setup(cube):
    p = cube.xyz.astype(np.float32)
    views = []
    for across, axle in ((2, 0), (0, 2)):  # wheels on the two x sides, or on the two z sides
        u, y, w = p[:, across], p[:, 1], p[:, axle]
        views.append({
            "turn": (np.arctan2(y, u) / TAU % 1).astype(np.float32), "r": np.hypot(u, y), "w": w / 1.33,
            "left": w < 0, "rim": np.abs(w) > 0.94, "road": (np.arctan2(w, -y) / TAU).astype(np.float32),  # 0 under us, 0.5 over the top
        })
    return {"hero": Hero("lead", 300, 900), "score": Score(), "at": Place(cube), "p": p, "views": views,
            "spin": 0.0, "breath": 0.0, "bend": 0.0, "roll": 0.0, "pop": 9.0, "spoke": 0, "ridden": 0.0}


def add(rgb, tint, amount):
    on = np.flatnonzero(amount)
    rgb[on] += np.asarray(amount[on], np.float32)[:, None] * np.asarray(tint, np.float32)


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats, warp = s.ear, f.dt / s.span, f.knob["warp"]
    if f.discontinuity:
        st.update(ridden=0.0, bend=0.0, pop=9.0)
    alive = min(1.0, 3 * f.energy)
    storm = s.storm > 0.5 and s.drops > 0
    resting = not storm and s.drive < 0.4 and s.calm > 3 and s.drops > 0
    scene = (s.scene + max(0, s.drops - 1)) % 4 if storm else -1
    way = 1 if s.drops % 2 == 0 else -1
    v = st["views"][s.drops // 2 % 2]
    one, two = (c["violet"], c["mustard"]) if s.drops % 2 == 0 or s.drops == 1 else (c["mustard"], c["violet"])
    st["ridden"] += beats
    st["pop"] += beats
    push = 1 / 32 if resting else 1 / 16 if not storm else 1 / 12
    st["spin"] += way * beats * push * f.knob["speed"] * (1 + 0.8 * ear.thump * s.drive)
    st["roll"] += way * beats * f.knob["speed"]
    st["breath"] += beats * TAU / (16 if resting else 8)
    st["bend"] += ((1.0 if storm else 0.0) - st["bend"]) * (1 - np.exp(-beats / 1.2))
    if h.note:
        st["pop"], st["spoke"] = 0.0, st["spoke"] + 1

    # How far gone he is: round, then egg-shaped, then breathing
    trip = 3 if s.drops else min(3, int(st["ridden"] // 32))
    egg = warp * (0.0, 0.0, 0.16, 0.20)[trip]
    lung = warp * 0.13 * np.sin(st["breath"]) * (trip == 3)
    turn = v["turn"] - st["spin"]
    both = trip >= 1

    # The rims
    size = 1.52 + lung * np.where(v["left"], 1, -1) + egg * np.cos(TAU * (v["turn"] - 0.5 * st["spin"]))
    rim = v["rim"] & (np.abs(v["r"] - size) < 0.045 + 0.03 * ear.thump)
    if not both:
        rim &= v["left"]

    def spokes(count, wide, phase=0.0):
        return (turn * count + phase) % 1 < wide

    hit = float(np.exp(-st["pop"] / 0.45))
    if scene < 0:
        # On the road. The spokes thicken with the kick, and thin right down when he rests.
        lean = np.where(v["left"], 0.0, 0.5) + egg * 1.4 * np.sin(TAU * v["turn"] + st["breath"] / 2)
        thick = 0.11 if resting else 0.13 + 0.10 * ear.thump * s.drive
        on = spokes(6, thick, lean) & v["rim"]
        if not both:
            on &= v["left"]
        add(rgb, one, on * ((0.55 + 0.45 * hit) * alive))
        if trip >= 1 and not resting:  # the road going by underneath
            dash = (np.abs(v["road"]) < 0.115) & ~v["rim"] & ((v["w"] * 2 + st["roll"] / 2) % 1 < 0.4)
            add(rgb, two, dash * (0.45 * alive))
    else:
        beat = 0.68 + 0.32 * ear.thump
        curl = st["bend"] * way
        if scene == 0:
            # Spirals: bent with distance from the hub, and wound across from wheel to wheel
            on = spokes(3, 0.40 - 0.10 * st["bend"], curl * (0.75 * v["w"] + 1.2 * (v["r"] - 1.3)))
            add(rgb, one, on * beat)
        elif scene == 1:
            # The road has come right over the top
            line = (v["road"] * 8 - st["roll"] / 2) % 1
            add(rgb, two, (line < 0.34) * beat)
            add(rgb, one, ((line > 0.60) & (line < 0.68)) * 0.9)
        elif scene == 2:
            # Three spokes against five, one wheel each way: only where they disagree
            other = ((v["turn"] + st["spin"]) * 5 + 0.3 * v["w"]) % 1 < 0.26
            mine = spokes(3, 0.26, -0.3 * v["w"])
            add(rgb, one, (mine & ~other) * beat)
            add(rgb, two, (other & ~mine) * beat)
        else:
            # Melting: the spokes sag in waves and drip down the posts
            sag = 0.35 * warp * np.sin(4.2 * v["r"] + 3 * v["w"] + st["breath"]) + 0.5 * v["w"]
            add(rgb, one, spokes(4, 0.26, sag) * beat)
            lane = np.floor((st["p"][:, 0] * 11) % 5) * 0.21
            drip = (g.y * 0.5 + 0.5 + lane + abs(st["roll"]) / 8) % 1
            add(rgb, two, (g.post & (drip < 0.17)) * (0.35 + 0.65 * (1 - drip / 0.17)))
    if 0 <= s.since < 8:
        # The road peels off the floor and goes up both sides and over
        reach = 0.13 + 0.40 * min(1.0, s.since / 4) ** 1.3
        front = np.abs(np.abs(v["road"]) - reach) < 0.022
        road = (np.abs(v["road"]) < reach) & ((v["road"] * 8 - st["roll"] / 2) % 1 < 0.42)
        # Asphalt is black: under the road there are no wheels, only its dashes
        away = float(np.clip((8 - s.since) / 2, 0, 1))
        rgb[np.abs(v["road"]) < reach + 0.03] *= 1 - away
        rgb[road] = np.maximum(rgb[road], two * away)
        if s.since < 4:
            rgb[front] = c["rose"]

    rgb *= s.light
    # The tune: the rims flare, and one spoke at a time goes white
    add(rgb, two, rim * ((0.75 + 0.45 * h.shine) * alive * s.hero_light * (scene != 1) * (s.since > 6)))
    if hit > 0.05 and s.since > 6 and scene != 1:
        k = st["spoke"] % 6
        white = np.abs((turn * 6 - k + 3) % 6 - 3 + (0.5 if st["spoke"] % 2 else 0.0)) < 0.20
        white &= v["rim"] & (v["left"] if st["spoke"] % 2 == 0 else ~v["left"])
        rgb[white] = rgb[white] * (1 - hit) + c["rose"] * (hit * s.hero_light)
