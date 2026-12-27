"""The shuttle Atlantis getting a lift home on a jumbo's back. A long white airliner fills the bottom of the front,
windows running along it and its fin up one post; bolted on top is a black-bellied glider, and the struts between them
glow and creak on the bass. Clay and dusk bands of desert slide beneath. The drop fires the bolts: the jet falls away
through the floor and the little one hangs there, tips its nose down and comes in alone. At full power it banks from
side to side in hard S-turns with plasma torn up off its belly, black to cherry to white with the bass, its famous
double boom cracks outward in twin bars on the kick, and the runway runs at the crowd on the snare."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Atlantis", "artist": "Enei", "bpm": 175, "seconds": 353}
SWATCHES = {"jet": "#dfeaff", "cherry": "#ff1408", "hot": "#ffb060", "clay": "#b8431a", "dusk": "#3a1a9c", "lamp": "#2f7bff"}


def setup(cube):
    g = Place(cube)
    return {"hero": Hero("bass", 45, 240), "score": Score(), "at": g,
            "front": (0.12 + 0.88 * np.clip((g.z + 1) / 2, 0, 1)).astype(np.float32),
            "nose_on": np.clip(g.z, 0.05, 1).astype(np.float32) ** 2,  # the pair is seen from the crowd only
            "floor": g.y < -0.82, "roof": g.y > 0.82, "face": g.z > 0.82,
            # from the middle of each side of the front out to its corners
            "out": np.minimum(np.maximum(np.abs(g.x), np.abs(g.y)), np.where(g.post, np.abs(g.y), np.where(np.abs(g.x) < 0.95, np.abs(g.x), np.abs(g.z)))).astype(np.float32),
            "booms": [], "lamps": 9.0, "roll": 0.0, "bank": 1.0, "heat": 0.0, "slide": 0.0, "beats": 0.0, "loud": 0.0, "turned": 0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, front = st["hero"], st["at"], st["front"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st["booms"].clear()
    alive = min(1.0, 4 * f.energy)
    st["loud"] += (max(s.drive, 1.0 if s.since < 20 else 0) - st["loud"]) * (1 - np.exp(-step / 0.8))
    waiting = s.drops == 0 and f.track and f.track.phrase and f.track.phrase.kind != "chorus"
    loud = st["loud"] * (0.4 if waiting else 1.0)  # still bolted together until the first drop
    st["beats"] += step
    now = st["beats"]
    st["heat"] += (h.level - st["heat"]) * (1 - np.exp(-step / (0.10 if h.level > st["heat"] else 0.7)))
    heat = st["heat"]
    hold = float(np.clip((s.togo - 0.5) / 7, 0.15, 1)) if s.togo < 8 and s.since > 19 else 1.0
    belly = c["cherry"] + (c["hot"] - c["cherry"]) * max(0.0, heat * 1.6 - 0.7)
    solo = loud > 0.45
    scene = ("turns", "boom", "land", "pair")[(s.scene + 2 * (s.drops > 1)) % 4]

    # --- the desert, always sliding by beneath
    st["slide"] += step * (0.10 + 0.22 * loud)
    band = (0.9 * g.x + 0.5 * g.z + st["slide"]) % 1.0
    clay = st["floor"] * np.clip((0.24 - np.abs(band - 0.5)) * 20, 0, 1)
    rgb += c["clay"] * (clay * (0.30 + 0.35 * ear.rumble))[:, None]
    haze = (1 - g.z) / 2 * np.clip((0.17 - np.abs((0.8 * g.y + 0.5 * st["slide"]) % 1.0 - 0.5)) * 14, 0, 1)
    rgb += c["dusk"] * (haze * (0.55 + 0.35 * ear.rumble))[:, None]

    if not solo or s.since < 3.5:
        # --- bolted together: airliner below, glider on top, struts between
        near = st["nose_on"] * (1.0 if solo else 0.62)
        bump = 0.05 * np.sin(now * 2 * np.pi / 8) + 0.05 * heat * np.sin(now * 2 * np.pi * 1.5)  # rough air
        fall = 0.0 if not solo else 0.9 * s.since**1.5
        hull = -0.86 + bump - fall
        body = np.clip((0.17 - np.abs(g.y - hull)) * 25, 0, 1)
        panes = np.where((g.x * 7 + 0.5 * now) % 1.0 < 0.35, 0.25, 1.0)
        fin = g.post * (g.x > 0.8) * np.clip((0.62 - np.abs(g.y - hull - 0.45)) * 20, 0, 1)
        rgb += c["jet"] * ((body * panes + 0.7 * fin) * near * (0.55 + 0.25 * ear.thump))[:, None]
        if not solo:
            creak = 0.10 + 0.95 * heat
            rung = np.abs(g.y + 0.05) < 0.62 * creak
            strut = g.post * (g.x * g.z < 0.9) * rung * (0.55 + 0.45 * np.sin(26 * g.y - 1.2 * now) ** 2)
            rgb += belly * (strut * near * (0.35 + 0.65 * heat))[:, None]
            nose = -0.80 + 0.10 * np.sin(now * 2 * np.pi / 32)
            wing = np.clip((0.15 - np.abs(g.y - 0.88 - bump - 0.05 * np.sin(now * 2 * np.pi / 16) * g.x)) * 25, 0, 1) * (g.x > nose)
            tiles = np.where((g.x * 5 - g.z * 3) % 1.0 < 0.5, 1.0, 0.45)
            rgb += c["cherry"] * (wing * tiles * near * (0.28 + 0.7 * heat))[:, None]
            tip = np.clip(1.5 - np.abs(g.x - nose) * 14, 0, 1) * st["roof"]
            rgb += c["jet"] * (tip * near * 0.9)[:, None]

    if solo:
        # --- alone. The bank is thrown over every bar, and each kick shoves it further
        if ear.beat and ear.beats // 4 != st["turned"]:
            st["turned"] = ear.beats // 4
            st["bank"] = -st["bank"]
        st["roll"] += (st["bank"] - st["roll"]) * (1 - np.exp(-step / 0.55))
        roll = st["roll"] * (0.52 + 0.22 * ear.thump)
        nose, height = 0.22, 0.12
        fresh = np.clip(1 - s.since / 4, 0, 1)
        if scene == "land" and s.since > 16:  # down the glide path, sixteen beats from the roof to the floor
            path = now / 16 % 1.0
            height, roll, nose = 0.95 - 1.85 * path, roll * 0.35 * (1 - path), 0.30 * (1 - path)
        elif scene == "boom" and s.since > 16:
            height = 0.25 * np.sin(now * 2 * np.pi / 16)
        roll, height = roll * (1 - fresh), height + 0.30 * fresh  # it hangs level for a moment first
        gap = g.y - height - roll * g.x + nose * g.z
        thick = 0.15 + 0.09 * ear.thump
        wing = np.clip((thick - np.abs(gap)) * 25, 0, 1)
        # plasma torn upwards off the belly
        flame = np.clip(gap / (0.55 + 0.75 * heat), 0, 1)
        lick = np.square(np.sin(9 * g.lane * 6.28 + 7 * gap - 2.6 * now))
        plume = (gap > 0) * (1 - flame) ** 1.3 * (0.04 + 0.96 * lick)
        rgb += c["cherry"] * (plume * front * (0.60 + 0.65 * heat))[:, None]
        if scene == "pair" and s.since > 16:  # the jumbo comes back alongside, banked the other way
            other = g.y + 0.10 + roll * g.x + nose * g.z
            big = np.clip((0.17 - np.abs(other)) * 25, 0, 1) * np.where((g.x * 4 + g.y * 5 + now) % 1.0 < 0.3, 0.3, 1.0)
            rgb += c["jet"] * (big * front * 0.75)[:, None]

        # the double boom: twin bars from the middle of every side out to the corners
        if ear.kick:
            st["booms"] = st["booms"][-2:] + [0.0]
        if ear.snap and not ear.kick:
            st["lamps"] = 0.0
    st["booms"] = [b + step for b in st["booms"] if b < 1.4]
    strong = 1.0 if scene == "boom" or s.since < 16 else 0.6
    for age in st["booms"]:
        for lag, power in ((0.0, 1.0), (0.30, 0.8)):
            edge = 1.5 * age - lag
            if edge > 0:
                bar = np.clip((0.085 - np.abs(st["out"] - edge)) * 30, 0, 1)
                rgb += c["jet"] * (bar * front * power * strong * max(0.0, 1.6 * loud - 0.6) * np.exp(-age / 1.0))[:, None]

    # runway lights: down the sides towards the crowd, then in along the front to the middle
    st["lamps"] += step
    if st["lamps"] < 2 and loud > 0.3:
        dist = np.where(np.abs(g.x) > 0.9, (g.z + 1) / 2, 1 + (1 - np.abs(g.x))) * st["floor"] * ((g.z > 0.85) | (np.abs(g.x) > 0.85))
        lit = np.clip((0.75 - np.abs(dist - 2.4 * st["lamps"])) * 10, 0, 1) * ((dist * 6) % 1.0 < 0.6) * st["floor"]
        rgb += c["lamp"] * (lit * np.exp(-st["lamps"] / 0.8) * loud * 0.9)[:, None]
    rgb *= alive * hold * s.light

    if solo:  # the hero: the glider itself, its belly as hot as the bass
        core = c["cherry"] * 0.9 + (c["jet"] - c["cherry"] * 0.9) * float(np.clip(1.5 * heat - 0.45, 0, 1))
        rgb *= (1 - 0.85 * wing)[:, None]
        rgb += core * (wing * (0.62 + 0.38 * g.z.clip(0, 1) + 0.25 * heat) * alive * hold * s.hero_light)[:, None]
    if s.since < 2.5:  # the bolts
        burst = np.clip((0.12 + 0.35 * s.since - np.abs(g.y + 0.1)) * 18, 0, 1) * g.post
        rgb += c["hot"] * (burst * front * np.exp(-s.since / 0.8))[:, None]
