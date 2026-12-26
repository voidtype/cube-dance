"""Cheerfulness, fitted by the maintenance crew. A slack crimson mouth hangs along the bottom rails and two
galvanised hooks on wires haul its corners up the posts, one ratchet click a snare, left then right, slipping
back a little each time, until it's a grin that shakes with the strain and gives way. Every kick is a gulp that
runs from the middle of the lip out to the hooks, and the bass fills the lip.

At the drop the wires snap and the mouth turns inside out: square ivory teeth chatter round the rails and two jaws
clap shut on the snare. Every eight bars it does something else: the bass whips the lip up the posts, a hinged jaw
bites at the crowd, the loose hooks lash the floor. The second drop bites sideways and has gold teeth.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Happy Mode", "artist": "Current Value", "bpm": 175, "seconds": 294}
SWATCHES = {"lip": "#e0062c", "gulp": "#ff5a4a", "ivory": "#fff0c8", "steel": "#8fc4dc", "gold": "#ffa400"}
CLICKS = 6  # to haul one corner from slack to the top


def setup(cube):
    at = Place(cube)
    x, y, z, up = at.x, at.y, at.z, at.up
    mid = np.minimum(np.abs(x), np.abs(z))  # 0 in the middle of a rail, 1 at a post
    # Along the lip: 0 middle of a bottom rail, 1 the corner, 3 the top of the post, 4 middle of a top rail
    lip = np.where(up > 0.86, 1 + 2 * up + (1 - mid), mid + 2 * up)
    # Round the frame, one unit a side, the front from 0 to 1
    round_ = np.select([(z >= np.abs(x)), (x >= np.abs(z)), (-z >= np.abs(x))],
                       [(x + 1) / 2, 1 + (1 - z) / 2, 2 + (1 - x) / 2], 3 + (z + 1) / 2)
    rail = np.abs(y) > 0.8
    return {
        "hero": Hero("bass"), "score": Score(), "lip": lip.astype(np.float32), "round": round_.astype(np.float32),
        "right": x > 0, "rail": rail, "x": x.astype(np.float32), "y": y.astype(np.float32), "z": z.astype(np.float32),
        "up": up, "top": y > 0,
        "crowd": np.clip((z - 0.35) * 4, 0, 1).astype(np.float32),  # the mouth faces the crowd and curls a little round the sides
        "wide": np.where(z > -0.8, 1.0, 0.0).astype(np.float32),
        "clicks": [0, 0], "pull": [0.0, 0.0], "side": 0, "strain": 0, "gulps": [], "hoist": 0.0, "hoist_to": 0.0,
        "shift": 0.0, "shift_to": 0.0, "jaw": 1.0, "beat": 0.0, "lash": 0.0, "lash_to": 0.0, "count": 0, "bite": 0.0, "whip": 0.0,
        "teeth": 0.0,
    }


def crank(f, rgb, s, ear, way, much):
    """The mouth being hauled into a smile."""
    st, c, lip, dt = f.state, f.colour, f.state["lip"], f.dt
    slack = s.drive < 0.4
    click = ear.snap or slack and ear.beat and ear.beats % 4 == 0
    if click and st["beat"] > 0.4:
        side = st["side"] = 1 - st["side"]
        st["beat"] = 0.0
        if min(st["clicks"]) >= CLICKS:
            st["strain"] += 1
            if st["strain"] > 6 and s.togo > 24:  # too much: both corners drop and the crew starts again
                st["clicks"], st["strain"] = [0, 0], 0
        else:
            st["clicks"][side] = min(CLICKS, st["clicks"][side] + 1)
            st["pull"][side] += 0.55  # over the notch, then it slips back
        st["hoist_to"] += 0.5
    st["hoist"] += (st["hoist_to"] - st["hoist"]) * (1 - np.exp(-dt / (0.09 * s.span)))
    if ear.beat and s.drive > 0.3:
        st["gulps"] = st["gulps"][-2:] + [0.0]
    ends = []
    for j in (0, 1):
        st["pull"][j] += (st["clicks"][j] - st["pull"][j]) * (1 - np.exp(-dt / (0.45 * s.span)))
        tight = np.clip(st["pull"][j] / CLICKS, 0, 1.05)
        shake = 0.07 * tight**3 * np.sin(f.t * 41 + 2 * j)
        ends.append(0.85 + 2.15 * tight + shake)
    end = np.where(st["right"], ends[1], ends[0])
    taut = np.clip((16 - s.togo) / 14, 0, 1)  # the last bars stretch the lip thin
    behind = end - lip
    body = np.clip(behind * 14, 0, 1)
    fill = (0.34 + 0.5 * st["hero"].level) * (1 - 0.65 * taut)
    rgb += c["lip"] * (body * fill * st["crowd"] * much)[:, None]
    for i in range(len(st["gulps"])):
        st["gulps"][i] += way * dt / s.span * 2.6
        g = st["gulps"][i]
        if 0 <= g < 3.4:
            lump = np.clip(2 - np.abs(lip - g) * 5.5, 0, 1) * body
            rgb += c["gulp"] * (lump * (1 - 0.5 * taut) * st["crowd"] * much)[:, None]
    # The wire above each corner, the hook on it, and the hoist's ratchet turning on the top rails
    up = st["up"]
    wire = (behind < 0) * (lip > 1.02) * (lip < 3.05) * 0.11
    hook = np.clip(2.2 - np.abs(behind + 0.12) * 11, 0, 1) * (0.75 + 0.45 * np.exp(-st["beat"] * 2.5))
    cog = ((st["round"] * 4 + st["hoist"]) % 1 < 0.38) * (up > 0.88) * (0.10 + 0.6 * np.exp(-st["beat"] * 2.0)) * (1 - 0.7 * taut)
    rgb += c["steel"] * ((np.maximum(wire, cog) + hook) * st["crowd"] * much)[:, None]


def tooth(st, per, shift, duty=0.40):
    """Square slabs round the frame, with hard gaps between them."""
    return ((st["round"] * per + shift) % 1 < duty).astype(np.float32)


def chatter(f, rgb, s, ear, scene, much):
    st, c, dt, lip, y = f.state, f.colour, f.dt, f.state["lip"], f.state["y"]
    hero, second, crowd = st["hero"], s.drops % 2 == 0, st["wide"] * (0.6 + 0.4 * st["crowd"])
    if ear.beat:
        st["shift_to"] += 0.5
        st["lash_to"] += 1.0
        st["count"] += 1
    if ear.snap:
        st["jaw"] = 0.0
    st["jaw"] += (1 - st["jaw"]) * (1 - np.exp(-dt / (0.55 * s.span)))
    for name, slow in (("shift", 0.07), ("lash", 0.22)):
        st[name] += (st[name + "_to"] - st[name]) * (1 - np.exp(-dt / (slow * s.span)))
    way = np.where(st["top"], 1.0, -1.0)
    slabs = tooth(st, 5, way * st["shift"])
    ivory = np.zeros(len(lip), np.float32)
    red = np.zeros(len(lip), np.float32)
    steel = np.zeros(len(lip), np.float32)
    if scene == 0:  # chattering: rails shuffle on the kick, the jaws clap on the snare
        gap = 0.04 + 0.5 * st["jaw"]
        cut = (np.abs(y) * 5) % 1 > 0.4
        ivory = np.where(st["rail"], slabs, (np.abs(y) > gap) * cut)
        red = (~st["rail"] & (np.abs(y) < gap)) * hero.level**2 * 0.9
    elif scene == 1:  # the bass whips the lip up the posts, under a row of upper teeth
        st["whip"] += (hero.level - st["whip"]) * (1 - np.exp(-dt / (0.12 * s.span)))
        reach = 0.7 + 2.3 * st["whip"]
        body = np.clip((reach - lip) * 12, 0, 1) * np.clip((lip - reach + 1.7) * 4, 0, 1)
        red = body * 0.9 * st["crowd"]
        steel = np.clip(2 - np.abs(reach - lip) * 9, 0, 1)
        ivory = slabs * (y > 0.8)
    elif scene == 2:  # a jaw hinged at the back bites at the crowd, sideways the second time
        jaw = np.abs(st["x"] if second else y)
        edge = (0.04 + 0.42 * st["jaw"]) * (st["z"] + 1.15)
        inside = (jaw > edge) & (jaw < edge + 0.55)
        lengthways = y if second else st["round"] * 2
        ivory = inside * ((lengthways * 2.5 + 0.5 * (st["count"] % 2)) % 1 < 0.6)
        red = np.clip(1.6 - np.abs(jaw - edge) * 14, 0, 1)
    else:  # the loose hooks lash the floor, crossing in front, and knock the teeth above about
        swing = 1.25 * np.sin(st["lash"] * np.pi / 2 + 0.6)
        place = (st["round"] + 1.5) % 4 - 2  # 0 in the middle of the front
        for side in (-1, 1):
            off = (place - side * swing) * np.sign(np.cos(st["lash"] * np.pi / 2 + 0.6)) * side
            tail = np.where(off < 0, np.clip(1 + off / 0.85, 0, 1) ** 1.5, np.clip(1 - off * 12, 0, 1))
            steel = np.maximum(steel, tail * np.clip((0.1 + 0.75 * (1 - st["jaw"]) - st["up"]) * 9 + 1, 0, 1))
        ivory = slabs * (y > 0.8) + (~st["rail"]) * (y > 1 - 1.5 * hero.level) * ((y * 5) % 1 > 0.25)
        red = (y < -0.8) * hero.level * 0.35
    shown = np.clip((s.since * 3.5 - lip) * 6, 0, 1) if s.since < 2 else 1.0  # turned inside out from the middle of the lip
    pale = c["ivory"][None] if not second else np.where(
        ((st["round"] * 5 + way * st["shift"]).astype(int) % 3 == 0)[:, None], c["gold"], c["ivory"])
    rgb += pale * (ivory * (0.72 + 0.28 * ear.thump) * crowd * shown * much)[:, None]
    rgb += c["lip"] * (red * crowd * much)[:, None]
    rgb += c["steel"] * (steel * crowd * much)[:, None]
    if s.since < 1.5:  # both wires snap and fly
        fly = np.clip(2 - np.abs(lip - 3.6 * s.since) * 5, 0, 1)
        rgb += c["gulp"] * (fly * (1.5 - s.since))[:, None]


def render(f, rgb):
    st = f.state
    s = st["score"].follow(f, st["hero"])
    ear = s.ear
    if f.discontinuity:
        st.update(clicks=[0, 0], pull=[0.0, 0.0], strain=0, gulps=[], teeth=0.0)
    way = 0 if f.freeze else 1
    st["beat"] += f.dt / s.span
    if s.drop:
        st.update(clicks=[0, 0], pull=[0.0, 0.0], strain=0, gulps=[], teeth=1.0)
    going = s.drive > 0.35 and s.storm > 0.45 and (s.drops > 0 or s.opened > 64)
    st["teeth"] += (going - st["teeth"]) * (1 - np.exp(-f.dt / (0.6 * s.span)))
    alive = min(1.0, 4 * f.energy)
    if st["teeth"] > 0.02:
        order = (0, 1, 2, 3) if s.drops % 2 else (2, 0, 3, 1)
        chatter(f, rgb, s, ear, order[s.scene % 4], st["teeth"] * alive)
    if st["teeth"] < 0.98:
        crank(f, rgb, s, ear, way, (1 - st["teeth"]) * alive)
    rgb *= 0.35 * s.light + 0.65 * s.hero_light if s.light < s.hero_light else s.light
