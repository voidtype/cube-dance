"""Skittles for the reaper. Eight bone-white figures, a body and a head each, stand with their feet in the
eight corners. Each bass note knocks the next one flat along its rail: it topples, lands in a puff of dust and
stays there as a dull heap, and the bullet runs on to mark who's next. When the eighth is down there's
nothing but dust, then they get up again. With no beat there's one survivor, who creeps from corner to corner.
On the drop they all stand up at once, for a scythe: a tilted, tapering blade of cold blue that goes round the
frame and mows them down in one sweep, and they rise behind it to be mown again. Between the sweeps the
bass guns them down in pairs. The second drop has two blades and four giants, each as tall as its post.
While the beat plays there's a crowd of small ones along the front rails, and every beat takes the next row of them; each kick
fires blue tracers from the back of the cube to the front, and each clap sends dust boiling up the posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, TAU, turned

API = 1
SONG = {"title": "Queen - The Game - 03 - Another One Bites the Dust", "artist": "", "bpm": 110.02, "seconds": 217}
SWATCHES = {"bone": "#fff3dc", "dust": "#a8652c", "steel": "#2f5bff", "edge": "#c4d6ff"}
RING = (0, 1, 5, 4)                                          # the corners going round, on the ground


def setup(cube):
    after = {}
    for i, c in enumerate(RING):
        after[c] = RING[(i + 1) % 4]                          # on the ground they fall one way round
        after[c | 2] = RING[(i - 1) % 4] | 2                  # and overhead the other
    # They don't go in order round the ring: across, and up and down
    order = [0, 5 | 2, 5, 0 | 2, 1, 4 | 2, 4, 1 | 2]
    stand = [cube.route(c, c ^ 2) for c in range(8)]
    lie = [cube.route(c, after[c]) for c in range(8)]
    angle = np.array([np.arctan2(cube.corner_xyz[c][2], cube.corner_xyz[c][0]) for c in range(8)])
    at, p = Place(cube), np.clip(cube.xyz / 1.3, -1, 1).astype(np.float32)
    row = np.flatnonzero((at.lane < 0.6) & (p[:, 2] > 0.74) & (np.abs(p[:, 1]) > 0.74) & (np.abs(p[:, 0]) < 0.84))
    pin = np.abs(p[row, 0]) / 0.84 * 4                        # four small ones each side of the middle, on both rails
    number = np.clip(pin.astype(int), 0, 3)
    side = np.flatnonzero((at.lane < 0.6) & (np.abs(p[:, 0]) > 0.74) & (np.abs(p[:, 1]) > 0.74) & (p[:, 2] < 0.95))
    poles = np.flatnonzero(at.post)
    return {"row": row, "low": p[row, 1] < 0, "number": np.where(p[row, 1] > 0, 3 - number, number), "body": _figure(pin % 1, 0.88), "taken": 0, "took": 9.0,
            "side": side, "deep": p[side, 2], "poles": poles, "tall": p[poles, 1], "speck": at.grain[poles],
            "fired": 9.0, "clap": 9.0,
            "hero": Hero("bass", 45, 230), "score": Score(), "at": at, "stand": stand, "lie": lie, "order": order,
            "after": after, "angle": angle, "xyz": cube.xyz.astype(np.float32), "fall": np.zeros(8), "down": np.zeros(8, bool),
            "flare": np.zeros(8), "ago": np.full(8, 99.0), "next": 0, "rest": 0.0, "blade": 0.0, "giant": 0.0,
            "lone": 0, "walk": 0.0, "hit": 0.0}


def _figure(at, length):
    """A body, a gap and a head, along a strip measured from the feet."""
    r = at / max(length, 1e-3)
    return (r < 0.70) | (r > 0.79) & (r < 1.0)


def _knock(st, who):
    st["down"][who] = True
    st["flare"][who], st["ago"][who] = 1.0, 0.0


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, p = s.ear, st["xyz"]
    beats = 0 if f.freeze else f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    storm = float(np.clip((s.storm - 0.6) / 0.3, 0, 1)) if s.drops else 0.0  # a verse goes back to the start
    if f.discontinuity:
        st["down"][:], st["fall"][:], st["ago"][:], st["next"], st["rest"] = False, 0, 99, 0, 0.0
    twice = s.drops >= 2
    mowing = storm > 0.5 and s.scene % 2 == 0
    st["hit"] = 1.0 if ear.beat else st["hit"] * np.exp(-beats / 0.4)
    st["flare"] *= np.exp(-beats / 0.6)
    st["ago"] += beats
    lone = s.drive < 0.5 and s.calm > 3 and storm < 0.5

    # --- who falls and who gets up
    if s.drop:
        st["down"][:], st["fall"][:], st["flare"][:], st["blade"], st["next"] = False, 0, 1.0, -2.2, 0
    if mowing:
        was = st["blade"]
        st["blade"] += beats * TAU / (4 if s.since < 4 else 8)
        for arm in range(1 + twice):
            to = st["angle"] + arm * np.pi
            passed = np.floor((st["blade"] - to) / TAU) > np.floor((was - to) / TAU)
            for who in np.flatnonzero(passed & ~st["down"]):
                _knock(st, who)
        st["down"] &= st["ago"] < (1.9 if twice else 3.6)     # they're up again before it's back
    elif lone:
        st["down"][:] = True
        st["ago"][:] = np.maximum(st["ago"], 3)
        st["next"] = 0
    else:
        if h.note and not st["down"].all():
            for _ in range(2 if storm > 0.5 else 1):
                _knock(st, st["order"][st["next"] % 8])
                st["next"] += 1
            st["rest"] = 0.0
        if st["down"].all():
            st["rest"] += beats
            if st["rest"] > 1.0 and (ear.beat or st["rest"] > 2.5):
                st["down"][:], st["next"], st["rest"] = False, 0, 0.0
    step = np.where(st["down"], beats / 0.32, -beats / 0.6)
    st["fall"] = np.clip(st["fall"] + step, 0, 1)
    st["giant"] += ((twice and mowing) - st["giant"]) * (1 - np.exp(-beats / 0.3))

    # --- the crowd of small ones, the tracers and the dust: as strong as the beat
    go = s.drive * alive * (1.0 if storm > 0.5 else 0.72)
    st["took"] += beats
    st["fired"] = 0.0 if ear.kick else st["fired"] + beats
    st["clap"] = 0.0 if ear.snap else st["clap"] + beats
    if ear.beat and s.drive > 0.4:
        st["taken"], st["took"] = (st["taken"] + 1) % 6, 0.0  # four rows, a beat of dust, and they're back
    if go > 0.05:
        n, k = st["number"], st["taken"]
        body = st["body"] & (st["low"] | (storm > 0.5 and not mowing))       # one row in a verse, two in a chorus
        rgb[st["row"][body & (n >= k)]] += c["bone"] * np.float32((0.62 + 0.25 * st["hit"]) * go)
        just = body & (n == k - 1)                            # hit: a flash of white, then a heap of dust
        rgb[st["row"][just]] += (c["bone"] * np.float32(1.1 * go * np.exp(-st["took"] / 0.25)) + c["dust"] * np.float32(0.8 * go * np.exp(-st["took"] / 1.5)))
        if st["fired"] < 1.4:
            behind = -1 + 2.4 * st["fired"] - st["deep"]
            on = np.flatnonzero((behind > 0) & (behind < 0.6))
            rgb[st["side"][on]] += np.outer((1 - behind[on] / 0.6) * go * 1.1, c["steel"]).astype(np.float32)
            rgb[st["side"][np.abs(behind) < 0.09]] = c["edge"] * np.float32(go)
        if st["clap"] < 1.4:                                  # a puff that climbs, thinning out
            up = (np.abs(st["tall"] + 1 - 1.3 * st["clap"]) < 0.24) & (st["speck"] > 0.35 + 0.3 * st["clap"])
            rgb[st["poles"][up]] += c["dust"] * np.float32(go * 1.2 * np.exp(-st["clap"] / 0.9))

    # --- the blade: a thin tilted sheet, only just behind its own edge, tapering to nothing
    if storm > 0.02 and mowing:
        q = turned(p, yaw=0.0, roll=0.42, pitch=0.25 * np.sin(TAU * s.since / 32))
        around = np.arctan2(p[:, 2], p[:, 0])
        for arm in range(1 + twice):
            behind = (st["blade"] + arm * np.pi - around) % TAU
            taper = np.clip(1 - behind / 3.4, 0, 1)
            high = q[:, 1] * (1 if arm == 0 else -1)
            blade = np.abs(high - 0.1) < 0.55 * taper
            keen = (np.abs(high - 0.1 + 0.55 * taper) < 0.07) & (taper > 0)
            tip = (np.minimum(behind, TAU - behind) < 0.13)   # the edge that does the cutting, top to bottom
            on = np.flatnonzero(blade)
            rgb[on] += c["steel"] * np.float32((0.35 + 0.95 * taper[on]) * storm)[:, None]
            on = np.flatnonzero(keen | tip)
            rgb[on] += c["edge"] * np.float32((keen[on] * taper[on] * 0.8 + tip[on] * 1.1) * storm)[:, None]
    rgb *= s.light

    # --- the figures
    light = alive * s.hero_light
    for who in range(8):
        tall = 0.33 + 0.09 * storm                            # they stand taller in the chorus
        size = tall * (1 - st["giant"]) if who & 2 else tall + (0.96 - tall) * st["giant"]
        if size < 0.05:
            continue
        turn = st["fall"][who] ** 2 * np.pi / 2               # slow to tip, quick to land
        up, flat = np.cos(turn), np.sin(turn)
        fresh = st["flare"][who]
        idx, along = st["stand"][who]
        if up > 0.05 and not lone:
            on = _figure(along, size * up)
            rgb[idx] = np.where(on[:, None], np.maximum(rgb[idx], c["bone"] * ((0.50 + 0.10 * st["hit"] + 0.5 * fresh) * light)), rgb[idx])
        idx, along = st["lie"][who]
        ago = st["ago"][who]
        if flat > 0.05 and ago < 5:
            heap = np.exp(-ago / 1.7)
            on = _figure(along, (0.46 + 0.4 * st["giant"] * (who & 2 == 0)) * flat)
            tone = c["bone"] * (1.2 * fresh) + c["dust"] * (0.55 * heap * (1 - fresh))
            rgb[idx] += np.outer(on, tone * light).astype(np.float32)
        if ago < 2.5 and flat > 0.9 and not lone:             # the puff, thrown up where the head lands
            grain = g.grain[idx]
            puff = np.abs(along - 0.40) < 0.05 + 0.20 * min(1.0, ago * 1.6)
            rgb[idx] += np.outer(puff * (grain > 0.35 + 0.22 * ago), c["dust"] * (1.3 * np.exp(-ago / 0.8) * light)).astype(np.float32)
            idx, along = st["stand"][st["after"][who]]        # dust hanging over the place it fell towards
            rise = (along < 0.10 + 0.25 * min(1.0, ago)) & (g.grain[idx] > 0.72 + 0.1 * ago)
            rgb[idx] += np.outer(rise, c["dust"] * (0.9 * np.exp(-ago / 0.9) * light)).astype(np.float32)
    # The bullet runs on from the last to fall, and marks the next one's feet
    if not mowing and not lone and st["next"] % 8 and not st["down"].all():
        mark = st["order"][st["next"] % 8]
        idx, along = st["lie"][mark]
        ago = st["ago"][st["order"][st["next"] % 8 - 1]]
        came = 1 - min(1.0, ago / 0.5)
        shot = (np.abs(along - came) < 0.07) if came > 0 else along < 0.07
        rgb[idx] += np.outer(shot, c["steel"] * ((1.3 if came > 0 else 0.8) * light)).astype(np.float32)

    # --- the last one standing, when the beat has gone: a slow walk along the rails, dust falling round them
    if lone:
        quiet = min(1.0, s.calm / 6) * light
        st["walk"] += beats / 8
        if st["walk"] >= 1:
            st["walk"] -= 1
            st["lone"] = (st["lone"] + 1) % 4
        here, there = RING[st["lone"]], RING[(st["lone"] + 1) % 4]
        near = here if st["walk"] < 0.5 else there
        idx, along = st["stand"][near]
        gone = abs(st["walk"] - 0.5) * 2                      # it sinks into the ground halfway
        rgb[idx] += np.outer(_figure(along, 0.5 * gone), c["bone"] * quiet).astype(np.float32)
        idx, along = f.cube.route(here, there)
        rgb[idx] += np.outer(np.abs(along - st["walk"]) < 0.08, c["bone"] * (0.8 * quiet)).astype(np.float32)
        fall = (g.up * 2 + s.calm / 8 + g.lane) % 1
        rgb += c["dust"] * ((fall < 0.10) * (g.lane < 0.35) * 0.65 * quiet)[:, None]
