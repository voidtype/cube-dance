"""A vase already knocked off the mantelpiece. A cornflower-blue sheet tips off the roof and falls in long stretched
seconds, turning over as it goes, so the frame cuts it at two tilted bars that slide down the front posts and swing
through the rails, with its water peeling off behind. Two warm hands creep down the front posts and in along the
floor, a notch on every beat, always late. The chorus shuts them on nothing: blue splinters burst out of the floor in
hard shards, again on every kick, and the hands stay cupped there glowing, with an empty gap between them the exact
width of what they missed. The singer lights that gap. In later choruses the shards fly back in for eight bars, as if
it could be undone, and then it breaks again.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score, slab, turned

API = 1
SONG = {"title": "It's Too Late", "artist": "Evermore", "bpm": 139.0, "seconds": 235}
SWATCHES = {"vase": "#3565ff", "deep": "#1524c8", "water": "#b8ecff", "splinter": "#0f3cff", "hand": "#ff6a22", "palm": "#ffc27a"}
FALL = 32  # beats from the shelf to the floor


def setup(cube):
    at = Place(cube)
    rail = ~at.post & ~at.corner
    front = at.z > 0.7
    # Down a front post and in along the floor to the middle: 0 at the roof, 1 at the floor, 1.5 in the middle
    reach = np.where(at.post | at.corner, 1 - at.up, 1 + (1 - np.abs(at.x)) / 2)
    reach = np.where(front & ~(rail & (at.y > 0)), reach, -9.0)
    away = np.linalg.norm(cube.xyz - np.array([0, -1.3, 1.3]), axis=1) / 2.6   # from where it hits, in edges
    lane = at.lane
    return {"hero": Hero("voice", 280, 1200), "score": Score(), "at": at, "rail": rail, "front": front,
            "reach": reach, "away": away, "xyz": cube.xyz.astype(np.float32),
            "pace": 0.75 + 0.5 * lane, "tint": (lane * 4).astype(int), "size": np.where(front, 0.56, 0.24),
            "fall": 0.0, "grip": 0.0, "fly": 0.0, "hit": 0.0, "crack": 0.0, "wave": 9.0, "broken": 0.0, "sing": 0.0,
            "gap": 0.25, "shelf": (at.y > 0.7) & front & rail}


def render(f, rgb):
    st, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(fall=0.0, grip=0.0, broken=0.0, wave=9.0)
    drive, alive = s.drive, min(1.0, 3 * f.energy)
    busy = float(np.clip((drive - 0.25) / 0.4, 0, 1))
    if ear.beat:
        st["hit"] = 1.0
    if ear.snap:
        st["crack"] = 1.0
    st["hit"] *= np.exp(-step / 0.45)
    st["crack"] *= np.exp(-step / 0.4)
    chorus = s.storm > 0.62 and drive > 0.35
    if f.track is None:                       # with no deck to say, let it fall again between breaks
        chorus = chorus and (s.since < 64 or ear.beats // 32 % 2 == 1)
    chorus = chorus or s.since < 16
    was = st["broken"]
    st["broken"] += (float(chorus) - was) * (1 - np.exp(-step / (0.06 if chorus else 1.0)))
    broken, whole = st["broken"], 1 - st["broken"]
    if s.drop:
        st["wave"], st["fly"] = 0.0, 0.0
    hush = float(np.clip((s.togo - 0.5) / 5, 0, 1))

    # --- the fall -------------------------------------------------------------------
    if chorus:
        st["fall"] = st["grip"] = 0.0
    else:
        st["fall"] = st["fall"] + step / FALL
        if s.togo < 16:                       # the deck knows when it lands
            st["fall"] += (1 - s.togo / FALL - st["fall"]) * (1 - np.exp(-step / 1.0))
        if st["fall"] >= 1:
            st["fall"], st["grip"] = 0.0, 0.0
    p = st["fall"]
    if whole > 0.02:
        thick = 0.13 + 0.09 * busy + 0.05 * st["hit"] * busy
        for lag, width, tone, much in ((0.0, thick, c["vase"], 1.15), (0.045, 0.055, c["water"], 0.8),
                                       (0.085, 0.045, c["water"], 0.5), (0.13, 0.04, c["vase"], 0.6)):
            q = max(0.0, p - lag * (0.6 + p))
            height = 1.12 - 2.25 * q ** 1.5
            body = slab(turned(st["xyz"], pitch=0.22, roll=0.35 + 6.283 * q, at=(0.0, height, 0.9)), width)
            lit = (body < 0) * np.where(st["front"], 1.0, 0.55)
            rgb += tone * (lit * much * whole * (0.75 + 0.4 * st["hit"] * busy))[:, None]
        # The shelf it left rattles on the snare, and the bass hums along the skirting it's heading for
        rattle = st["shelf"] & (np.abs(np.sin(9.4 * g.x)) > 1 - 0.8 * st["crack"])
        rgb += c["water"] * (rattle * st["crack"] * busy * whole * 0.8)[:, None]
        hum = st["rail"] & (g.y < 0) & (np.abs(np.where(st["front"], g.x, g.z)) < 0.2 + 0.7 * ear.rumble)
        rgb += c["deep"] * (hum * whole * (0.35 + 0.6 * ear.rumble) * (0.3 + 0.7 * busy))[:, None]

    # --- the hands -------------------------------------------------------------------
    if ear.beat or busy < 0.2:                # a notch nearer on the beat, a slow creep when there isn't one
        st["grip"] = p
    st["palm"] = st.get("palm", 0.0) + (0.12 + 1.18 * st["grip"] - st.get("palm", 0.0)) * (1 - np.exp(-step / 0.12))
    if whole > 0.02:
        behind = st["palm"] + 0.10 - st["reach"]
        fingers = (behind > 0) & (behind < 0.30) & ((behind % 0.075) > 0.016)
        tip = (behind > 0) & (behind < 0.075)
        rgb *= np.where(fingers, 0.15, 1.0)[:, None]
        rgb += c["hand"] * (fingers * whole * (0.6 + 0.6 * st["hit"] * busy))[:, None]
        rgb += c["palm"] * (tip * whole * (0.35 + 0.5 * st["hit"]))[:, None]

    # --- the break --------------------------------------------------------------------
    st["wave"] += step
    if broken > 0.02:
        undo = s.drops >= 2 and s.scene % 2 == 1
        st["fly"] += step * (0.20 + 0.75 * st["hit"]) * (-1 if undo else 1)
        shard = (st["away"] * 2.1 - st["fly"] * st["pace"] + 7 * g.lane) % 1.0
        edge = shard < st["size"] * (0.75 + 0.35 * st["hit"])
        reached = st["away"] < 0.25 + st["wave"] * 1.6    # they need a beat to cross the cube
        glow = np.array([1.0, 1.0, 1.0, 1.0])[st["tint"]] * np.where(st["front"], 1.0, 0.7)
        paint = np.stack((c["splinter"], c["deep"], c["splinter"], c["water"] * 0.7))[st["tint"]]
        rgb += paint * (edge * reached * glow * broken * (0.70 + 0.65 * st["hit"]))[:, None]
        # The snare chips white off every shard's leading edge
        chip = (shard < 0.10) if undo else (shard > st["size"] - 0.10) & edge
        rgb += c["water"] * (chip * reached * st["crack"] * broken * 0.6)[:, None]
        # Cupped hands: the floor corners and the feet of the front posts, and the floor up to the gap
        cup = (st["reach"] > 0.62 - 0.06 * st["hit"]) & (st["reach"] < 1.5 - st["gap"] / 2)
        line = (st["reach"] * 12 % 1.0) > 0.18
        rgb *= np.where(st["reach"] > 0.58, 1 - broken, 1.0)[:, None]
        rgb += c["hand"] * (cup * line * broken * (0.75 + 0.35 * st["hit"]))[:, None]

    rgb *= (0.35 + 0.65 * hush) * s.light * (0.2 + 0.8 * alive)

    # --- the singer: the glaze on the vase, then the hole where it was ----------------------
    goal = h.level if h.on else 0.0
    st["sing"] += (goal - st["sing"]) * (1 - np.exp(-step / (0.08 if goal > st["sing"] else 0.5)))
    sing = st["sing"] * alive * s.hero_light
    st["gap"] += (0.17 + 0.17 * h.pitch - st["gap"]) * (1 - np.exp(-step / 0.5))
    if broken > 0.02:
        near = np.abs(np.abs(g.x) - st["gap"])
        rim = st["rail"] & st["front"] & (near < 0.05 + 0.10 * sing)
        ghost = st["shelf"] & (np.abs(g.x) < st["gap"])
        rgb *= np.where(ghost, 1 - 0.9 * broken, 1.0)[:, None]
        rgb += c["water"] * ((rim * (0.4 + 0.9 * sing) + ghost * sing) * broken)[:, None]
    if whole > 0.02:
        height = 1.12 - 2.25 * p ** 1.5
        glaze = np.abs(turned(st["xyz"], pitch=0.22, roll=0.35 + 6.283 * p, at=(0.0, height, 0.9))[:, 1])
        rgb += c["water"] * ((glaze < 0.03 + 0.10 * sing) * sing * whole * 0.9)[:, None]
