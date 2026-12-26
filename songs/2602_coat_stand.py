"""A blanket den with a torch inside, and something with claws outside.

Bottle green and rust tartan hangs down the frame. A warm yellow torch spot hunts about behind it, hopping on to
each sung syllable, while three long blue claws slide across the cloth on every snare and stop. On the drop the
blanket is thrown up over the top, and the claws turn out to be a coat stand: its hard shadow is swung round the
front by the kicks, one arm fewer every eight bars, shrinking as the light walks up to it. The second drop has two
torches, so two shadows cross and cut each other. In the quiet the blanket comes down again.
"""
import numpy as np
from cube_dance.program import colour
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Don't Be Afraid", "artist": "Maduk", "bpm": 175, "seconds": 256}
SWATCHES = {"green": "#08783a", "rust": "#d8380a", "wool": "#ffd9a0", "claw": "#1c35ff", "torch": "#ffb020",
            "bulb": "#fff0c4"}
TAU = 2 * np.pi


def on_frame(p):
    """A point on the front square, 0 to 4 going round clockwise from the bottom left corner."""
    p = p % 4
    side, k = int(p), 2 * (p % 1) - 1
    return ((-1.0, k), (k, 1.0), (1.0, -k), (-k, -1.0))[side]


def setup(cube):
    at = Place(cube)
    # One repeat of the tartan: 0 green, 1 rust, 2 a pale thread, with dark gaps between
    v = np.arange(256) / 256
    sett = np.zeros((256, 3), np.float32)
    sett[(v < 0.46)] = colour(SWATCHES["green"])
    sett[(v > 0.54) & (v < 0.86)] = colour(SWATCHES["rust"])
    sett[(v > 0.91) & (v < 0.96)] = colour(SWATCHES["wool"])
    return {"hero": Hero("voice", 300, 1300), "score": Score(), "at": at, "sett": sett,
            "angle": (np.arctan2(at.y, at.x) / TAU % 1).astype(np.float32),
            "depth": np.clip(0.5 + 0.5 * at.z, 0, 1).astype(np.float32),
            "along": np.where(at.post, at.y, np.where(np.abs(at.x) < np.abs(at.z), at.x, at.z)).astype(np.float32),
            "torch": 0.5, "goal": 1.4, "claw": -0.9, "to": -0.9, "hem": -0.45, "spin": 0.0, "swing": 0.0,
            "front": at.z > 0.7, "turns": 1, "sway": 0.0, "pool": 0.5}


def render(f, rgb):
    st, c = f.state, f.colour
    h, g = st["hero"], st["at"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(claw=-0.9, to=-0.9, hem=-0.45, swing=0.0)
    alive = min(1.0, 4 * f.energy)
    storm = float(np.clip((s.storm - 0.58) / 0.3, 0, 1))  # the den stays a den until a real chorus
    big = storm > 0
    hold = float(np.clip((s.togo - 0.5) / 8, 0.22, 1)) if not big else 1.0  # huddle down before the drop

    # The torch looks for the noise: each syllable or bar sends it somewhere else on the front
    if h.note or ear.beat and ear.beats % 8 == 0:
        st["goal"] += (0.45, 0.7, -0.55, 0.9, -0.35)[int(f.cube.rng.integers(5))]
    st["torch"] += (st["goal"] - st["torch"]) * (1 - np.exp(-beats / 0.7))
    shake = 0.05 * np.sin(23 * f.t) * (1 - storm)
    tx, ty = on_frame(st["torch"] + shake)
    reach = np.hypot(g.x - tx, g.y - ty) + 0.75 * (1 - st["depth"])

    # Snares send the claws over, and there they stop
    if ear.snap and s.drive > 0.3 or ear.beat and ear.beats % 4 == 2:
        st["to"] = -st["to"]
    st["claw"] += (st["to"] - st["claw"]) * (1 - np.exp(-beats / 0.35))

    # The blanket: down in the den, flung over the top when the drop lands
    st["sway"] += beats / 8
    st["hem"] += ((1.5 if big else -0.62 + 0.3 * (1 - hold)) - st["hem"]) * (1 - np.exp(-beats / (0.9 if big else 5)))
    hem = st["hem"] + 0.16 * np.sin(TAU * st["sway"] + 2 * g.x + 1.4 * g.z)
    cloth = np.clip((g.y - hem) * 14, 0, 1)
    if cloth.any():
        wool = st["sett"][((st["along"] * 0.72 + 0.06 * np.sin(TAU * st["sway"])) % 1 * 256).astype(int) % 256]
        shown = np.clip((st["pool"] - reach) * 7, 0, 1)  # what the torch lights up from behind
        beat = ear.thump * s.drive
        rgb += wool * (cloth * alive * hold * (0.03 + (0.17 + 0.28 * beat) * st["depth"] ** 3 + 0.85 * shown))[:, None]
        st["pool"] += ((0.55 + 0.38 * beat + 0.15 * h.level) * (0.5 + 0.5 * hold) - st["pool"]) * (1 - np.exp(-dt / 0.03))
        rgb += c["torch"] * (cloth * shown * 0.16 * alive * hold)[:, None]
        # Three claws: hard blue bars that lean across the front
        lean = g.x * 0.9 + g.y * 0.45 - st["claw"] * 0.75
        near = (np.abs((lean / 0.44 + 0.5) % 1 - 0.5) < 0.22) & (np.abs(lean) < 0.66) & st["front"]
        paw = near * min(1.0, 2.5 * cloth.max())
        rgb *= (1 - paw)[:, None]
        rgb += c["claw"] * (paw * alive * hold * (0.28 + 0.95 * ear.crack))[:, None]
        # Its fringe, which is what you see fly up on the drop
        fringe = np.clip(1.4 - np.abs(g.y - hem) / 0.07, 0, 1)
        rgb += c["wool"] * (fringe * alive * hold * (0.35 + 0.9 * storm))[:, None]
        # The bass is under the floorboards
        boards = (g.y < -0.9) & (np.floor((st["along"] + 1) * 4) % 2 == ear.beats % 2)
        rgb += c["rust"] * (boards * ear.rumble * s.drive * 0.8 * hold * (1 - storm))[:, None]

    if storm > 0.02:
        # The coat stand's shadow in the torchlight. Kicks swing it and snares show the arms in blue.
        act = s.scene % 4
        arms = (3, 2, 1, 2)[act]
        walk = min(1.0, (s.since % 32) / 32) if s.since < 900 else 0.5
        if s.drop:
            st["turns"] = -st["turns"]
        if ear.beat or ear.kick:
            st["swing"] += 0.55
        go = st["swing"] * (1 - np.exp(-beats / 0.45))
        st["swing"] -= go
        st["spin"] += (go / max(2, arms) * 0.9 + 0.012 * beats) * (1 if s.scene % 2 else -1) * st["turns"]
        dark = (0.52, 0.55, 0.60, 0.50)[act] - 0.16 * walk  # it shrinks as the light walks up to it
        a = (st["angle"] - st["spin"]) * arms % 1
        shade = a < dark
        if s.drops >= 2:
            other = (st["angle"] + 0.8 * st["spin"] + 0.13) * (arms + 1) % 1 < dark
            shade = shade ^ other if act % 2 else shade & (other | st["front"])
        lit = ~shade
        far = 0.10 + 0.90 * st["depth"] ** 2
        room = storm * far * (0.85 + 0.3 * ear.thump)
        rgb += (c["torch"] * (lit * room)[:, None])
        hot = lit & (reach < 0.55 + 0.25 * ear.thump)
        rgb += c["bulb"] * (hot * storm * 0.6)[:, None]
        rgb += c["claw"] * (shade * st["front"] * storm * (1.0 * ear.crack ** 1.5))[:, None]
        rgb += c["rust"] * ((g.y < -0.9) & shade)[:, None] * (0.6 * ear.rumble * storm)

    rgb *= s.light
    # The torch itself, last: a small bright bulb that swells with the voice
    bulb = np.clip((0.20 + 0.12 * h.level - reach) * 14, 0, 1)
    rgb += c["bulb"] * (bulb * alive * (0.45 + 0.75 * h.level) * s.hero_light)[:, None]
