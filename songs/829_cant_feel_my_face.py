"""Going numb, then on fire. Warm brown and gold edges bounce with the bass, trading places beat by beat,
and the voice is a gold mouth that opens along the front top rail. Phrase by phrase edges turn frost pale:
they stop answering, crackle with rime and stay still, the front face last. When it's all numb there's a
hush and a match scrapes and catches in one front corner. The drop sets the suit alight: ragged flames
climb the posts, leaning left, then right with the step, and each sung note throws a tongue off the front."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU

API = 1
SONG = {"title": "Can't Feel My Face", "artist": "The Weeknd", "bpm": 108, "seconds": 213}
SWATCHES = {"brown": "#7a3208", "gold": "#ffb02e", "frost": "#a9d4ff", "flame": "#ff4a08", "ember": "#a81200",
            "core": "#fff0b8"}
# edges as Place numbers them, in the order they go numb: back ones first, the front face last
NUMB = (5, 8, 6, 4, 9, 7, 2, 0, 3, 11, 1, 10)


def setup(cube):
    g = Place(cube)
    turn = np.zeros(12, int)
    turn[list(NUMB)] = np.arange(12)
    along = np.where(g.post, g.y, np.where(np.abs(g.x) < np.abs(g.z), g.x, g.z))
    # rolling hills for the tops of the flames: position across the cube and time, wrapping both ways
    k = np.fft.rfftfreq(256) * 256
    seed = cube.rng.standard_normal((2, 256))
    hills = [np.fft.irfft(np.fft.rfft(w) * np.exp(-np.square(k / m))) for w, m in zip(seed, (14, 40))]
    hills = [(w / np.abs(w).max()).astype(np.float32) for w in hills]
    rime = (np.sin(47 * along + 9 * g.edge) + np.sin(31 * along - 5 * g.lane * TAU)) > 0.75
    match = np.linalg.norm(np.stack((g.x + 1, g.y + 1, g.z - 1), 1), axis=1) * 1.3
    return {"hero": Hero("voice", 330, 1100), "score": Score(), "at": g, "turn": turn[g.edge], "along": along,
            "hills": hills, "rime": rime, "match": match.astype(np.float32), "numb": 0.0, "step": 0, "hop": 0.0,
            "burn": 0.0, "lean": 0.0, "tongues": [], "mouth": 0.0, "thaw": 1.0, "strike": 0.0, "side": 1,
            "front": g.z > 0.8, "frontpost": g.z > 0.8, "seat": (g.x * 53 + g.z * 31 + 9 * g.lane).astype(np.float32)}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["numb"], st["tongues"] = 0.0, []
    alive = min(1.0, 3 * f.energy)
    landed = s.since < 4
    drive = 1.0 if landed else s.drive
    fire = float(np.clip(s.storm * 1.6 - 0.45, 0, 1)) if s.drops else 0.0
    if ear.beat:
        st["step"] += 1
        st["hop"] = 1.0
    st["hop"] *= np.exp(-beats / 0.55)
    st["mouth"] += (h.level - st["mouth"]) * (1 - np.exp(-beats / 0.12))

    # --- how numb: an edge for every eight beats of groove, all twelve by the time of the drop ------------
    goal = min(9.0, s.opened / 9) if fire < 0.3 else 0.0
    if s.togo < 24:
        goal = max(goal, 12.0 - max(0.0, s.togo - 3) * 0.5)
    st["numb"] += (goal - st["numb"]) * (1 - np.exp(-beats / (0.3 if fire > 0.3 else 1.2)))
    cold = np.clip(st["numb"] - st["turn"], 0, 1)
    # frost grows from both ends of an edge and closes in the middle, with a hard edge
    iced = np.abs(st["along"]) > 1.02 - 1.05 * cold
    iced &= cold > 0.01

    # --- the groove: half the edges, then the other half ---------------------------------------------------
    odd = (g.edge + st["step"]) % 2 == 0
    calm = 1 - drive
    if fire < 0.99:
        size = 0.30 + 0.70 * (0.55 * st["hop"] + 0.45 * ear.rumble)  # a bar that swells from the middle of the edge
        bar = np.abs(st["along"]) < size * (0.85 if drive > 0.4 else 0.50)
        on = bar & odd & ~iced
        lit = alive * (1 - fire) * (0.45 + 0.55 * drive)
        rgb += c["gold"] * (on * (0.45 + 0.50 * st["hop"]) * lit)[:, None]
        rest = (np.abs(st["along"]) < 0.45 * size) & ~odd & ~iced
        rgb += c["brown"] * (rest * 0.75 * lit)[:, None]
        if ear.crack > 0.05 and drive > 0.3:  # the clap snaps on the corners that can still feel it
            rgb += c["core"] * (g.corner & ~iced & (g.y > 0)).astype(np.float32)[:, None] * (0.9 * ear.crack * lit)
        # frost doesn't answer the beat at all. Only a slow glitter in the rime
        glit = st["rime"] & (np.sin(0.5 * f.t + TAU * g.grain) > 0.1)
        rgb += c["frost"] * (iced * (0.06 + 0.24 * (g.run % 2 == 0) + 0.66 * glit) * (1 - fire) * (0.5 + 0.5 * alive))[:, None]

    # --- the match, in the front corner on the left, over the last bars -----------------------------------
    near = float(np.clip(1 - s.togo / 6, 0, 1)) if s.togo < 6 else 0.0
    st["strike"] += (near - st["strike"]) * (1 - np.exp(-beats / 0.15))
    hush = 1.0 if s.togo > 8 or landed else 0.25 + 0.75 * max(0.0, s.togo - 2) / 6

    # --- the fire ------------------------------------------------------------------------------------------
    if s.drop:
        st["burn"] = 0.0
    st["burn"] += beats
    if fire > 0.01:
        side = 1 if st["step"] % 2 else -1
        st["lean"] += (side - st["lean"]) * (1 - np.exp(-beats / 0.22))
        scene = (s.scene + s.drops - 1) % 4
        t = st["burn"]
        a, b = st["hills"]
        rag = (0.62 * a[((st["seat"] * 1.0 + 24 * t).astype(int)) % 256]
               + 0.38 * b[((st["seat"] * 2.3 - 61 * t).astype(int)) % 256])
        if scene == 0:  # up from the floor, the weight on one foot
            way, foot = g.up, 0.50 + 0.34 * st["lean"] * g.x
        elif scene == 1:  # shoulders: it burns down from the roof and up from the floor, taking turns
            way = np.where(g.x * st["lean"] > 0, g.up, 1 - g.up)
            foot = 0.50
        elif scene == 2:  # lapels: along the front face from both sides to the middle
            way, foot = (1 - np.abs(g.x)) * 0.9 + 0.45 * np.where(g.z > 0, 0, 1 - np.abs(g.y)), 0.34 + 0.22 * (g.y * st["lean"] > 0)
            way = np.where(g.post, 0.5 + 0.5 * g.y * np.sign(st["lean"]) * np.sign(g.x), way)
            foot = foot + 0.12 * g.post
        else:  # a turn on the spot: the fire goes round him, one flame at front and one behind
            way = g.up
            foot = 0.24 + 0.72 * np.maximum(0, np.cos(TAU * (2 * (g.around - 0.25) - 0.25 * t))) ** 2
        high = foot * (0.72 + 0.50 * st["hop"] + 0.15 * ear.rumble) * min(1.0, 0.75 + 0.8 * t) + 0.17 * rag
        depth = high - way  # above 0 is in the flame
        body = depth > 0
        rgb += c["ember"] * (body * 0.75 * fire)[:, None]
        rgb += c["flame"] * ((body & (depth < 0.48)) * (0.75 + 0.35 * st["hop"]) * fire)[:, None]
        rgb += c["gold"] * ((body & (depth < 0.15)) * 1.0 * fire)[:, None]
        # the clap throws sparks off the tops
        if ear.crack > 0.05:
            fly = (way > high) & (way < high + 0.45) & (g.grain > 0.86)
            rgb += c["core"] * (fly * ear.crack * 1.1 * fire)[:, None]
        # bare posts hold a pinstripe of the suit, so the shape of him is always there
        rgb += c["brown"] * (g.post & ~body & (g.run % 2 == 0)).astype(np.float32)[:, None] * (0.35 * fire)

    rgb *= (1 - 0.30 * h.shine) * hush * s.light
    if st["strike"] > 0.02:  # scraped, then caught: outside the fade, it's the only light left
        k = st["strike"]
        jump = 0.75 + 0.25 * np.sin(23 * f.t) * np.sin(9.1 * f.t)
        head = np.clip((0.10 + 0.45 * k * jump - st["match"]) * 12, 0, 1)
        core = np.clip((0.05 + 0.22 * k * jump - st["match"]) * 12, 0, 1)
        rgb += (c["flame"] * (0.8 * k * head)[:, None] + c["core"] * (k * core)[:, None]) * (0 if landed else 1)

    # --- the voice -----------------------------------------------------------------------------------------
    m = st["mouth"] * alive * s.hero_light
    if h.note:
        st["side"] = -st["side"]
        if fire > 0.3:
            st["tongues"] = st["tongues"][-3:] + [[0.0, st["side"], float(np.clip(h.pitch, 0, 1))]]
    # singing: the mouth opens from the middle of the front top rail and turns down at the corners
    if m > 0.04 and fire < 0.7:
        reach = np.abs(g.x) + 0.9 * (0.9 - g.y).clip(0)
        mouth = st["front"] & (g.y > -0.1) & (reach < 0.10 + 0.95 * m)
        rgb *= 1 - 0.6 * mouth[:, None]
        rgb += (c["gold"] * 0.35 + c["core"] * 0.65) * (mouth * (0.35 + 0.75 * m) * hush * (1 - fire))[:, None]
    # burning: a white-hot tongue goes up one front post and licks along the rail
    for one in st["tongues"]:
        one[0] += beats
        path = np.where(g.x * one[1] > 0.8, g.up, 1.0 + (1 - g.x * one[1]) * 0.6)
        head = 0.25 + 1.5 * (1 - (1 - min(1.0, one[0] / 1.1)) ** 2) * (0.55 + 0.6 * one[2])
        lick = st["front"] & (g.up > 0.06) & ((g.up > 0.86) | (g.x * one[1] > 0.8)) & (path < head) & (path > head - 0.34)
        rgb += c["core"] * (lick * 1.25 * max(0.0, 1 - one[0] / 1.3) ** 0.5 * alive * s.hero_light)[:, None]
    st["tongues"] = [o for o in st["tongues"] if o[0] < 1.3 and fire > 0.1]
    np.clip(rgb, 0, 1, out=rgb)
