"""The present, as thin as a razor: one upright sheet of white, and colour only exists where it touches.

Quiet: the sheet steps across the front a beat at a time. Ahead of it is dull grey blocking, things that haven't
happened. Where it touches they are sharp green, then burnt orange, and behind it they've gone to ash violet.
When the drums hit, the sheet stops dead on a front post, and the future comes pouring into it instead: grey blocks
rush along the bars, catch green and orange as they get close, and vanish in the white. Each kick heaves them
closer and each snare throws a second thin sheet across the cube into the first. Before every new phrase the pour
hangs still in the dark, then the sheet is on the other post, or loose and slashing from side to side.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Right Now", "artist": "Break", "bpm": 172.0, "seconds": 360}
SWATCHES = {"now": "#f6faff", "green": "#4dff1f", "orange": "#ff5a0a", "ash": "#5a35a8", "grey": "#8a93a3"}
KNOBS = {"pour": Knob(1.0, 0.4, 1.8), "sheet": Knob(1.0, 0.5, 1.4)}
MID, BLOCK, LEAN = 1.17, 0.46, 0.35  # middle of a truss, length of a block, how far the sheet leans back (metres)


def setup(cube):
    x, y, z = cube.xyz.T
    at = Place(cube)
    # Pieces that move together: along a bar each side of the truss, up a post each hand's height
    high = np.floor((y + 1.4) / 0.35).astype(int)
    deep = np.floor((z + 1.4) / 0.35).astype(int)
    upright = np.abs(x) > 0.96
    piece = np.where(upright, 24 + high + 8 * deep + 64 * (x > 0), 2 * at.edge + (np.abs(z) > 1.17)) % 192
    return {"hero": Hero("voice", 350, 1300), "score": Score(), "x": x, "z": z, "front": z > 0.95,
            "piece": piece, "shift": cube.rng.random(192).astype(np.float32)[piece] * 4 * BLOCK,
            "dice": cube.rng.random((192, 64)).astype(np.float32), "paint": cube.rng.random((192, 64)) < 0.5,
            "loud": 0.0, "full": 0.4, "power": 0.0, "pouring": False, "sure": 0.0, "scene": 0, "land": 99.0,
            "X": -1.5, "goal": -1.5, "way": 1.0, "flow": 0.0, "to": 0.0, "kick": 0.0, "snare": 9.0,
            "togo": 64.0, "count": 0.0, "voice": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(count=0.0, snare=9.0, land=99.0, kick=0.0, sure=0.0)

    # How hard it's playing, against the loudest so far
    wave = f.audio.wave
    now = float(np.sqrt(np.square(wave).mean())) if wave is not None and len(wave) else 0.3 * f.energy
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-dt / 0.3))
    st["full"] = max(0.4, st["loud"], st["full"] * np.exp(-dt / 300))
    want = np.clip((st["loud"] / st["full"] - 0.5) / 0.35, 0, 1)
    st["power"] += (want - st["power"]) * (1 - np.exp(-dt / (0.12 if want > st["power"] else 1.2)))
    power, alive = st["power"], min(1.0, 3 * f.energy)

    # Where the phrase ends. With no deck, every sixty-four beats.
    st["count"] = (st["count"] + beats) % 64
    song = f.track if f.track and f.track.phrase else None
    left = song.next_phrase_in if song else None
    togo = left / s.span if left is not None else 64 - st["count"]
    turned = togo > st["togo"] + 3 and st["togo"] < 2
    st["togo"] = togo
    st["land"] += beats
    st["sure"] = max(0.0, st["sure"] - beats)
    if s.drop:
        st["sure"] = 32.0  # a drop pours for eight bars, even a gentle one
    was = st["pouring"]
    st["pouring"] = st["sure"] > 0 or power > (0.42 if was else 0.62)
    pouring = st["pouring"]
    if s.drop or pouring and (not was or turned):
        st["scene"] = 0 if not was else st["scene"] + 1
        st["land"] = 0.0
    slash = pouring and st["scene"] % 3 == 2
    # The last beats of a phrase hang still in the dark
    hold = np.clip((togo - 0.8) / (3.0 if pouring else 7.0), 0, 1) if st["land"] > 6 else 1.0

    # --- drums ---
    st["snare"] += beats
    if ear.snap and st["snare"] > 1.5:
        st["snare"] = 0.0
    if ear.kick:
        st["kick"] = 1.0
        st["to"] += 0.55 * f.knob["pour"]
    st["kick"] *= np.exp(-beats / 0.45)
    st["voice"] = 1.0 if h.note else st["voice"] * np.exp(-beats / 0.8)

    # --- where now is ---
    if slash:
        st["goal"] += st["way"] * beats * 0.95
    elif pouring:
        st["way"] = 1.0 if st["scene"] % 3 == 0 else -1.0  # the way it was going when it stopped
        st["goal"] = -MID * st["way"]
    elif ear.beat or st["snare"] > 4:
        st["goal"] += st["way"] * (0.17 if ear.beat else 0.1 * beats)
    if abs(st["goal"]) > 1.55 and st["goal"] * st["way"] > 0:
        st["way"], st["goal"] = -st["way"], 1.55 * np.sign(st["goal"])
    st["X"] += (st["goal"] - st["X"]) * (1 - np.exp(-dt / 0.05))
    d = st["way"] * (st["x"] - st["X"]) - LEAN * (MID - st["z"])  # metres ahead of the sheet

    # --- the blocks, ahead and behind ---
    if pouring:
        st["to"] += beats * 0.45 * f.knob["pour"] * (hold > 0.95)
        st["flow"] += (st["to"] - st["flow"]) * (1 - np.exp(-dt / 0.06))
    else:
        st["to"] = st["flow"]
    number = np.floor((d + st["shift"] + st["flow"]) / BLOCK).astype(int) % 64
    dice, paint = st["dice"][st["piece"], number], st["paint"][st["piece"], number]
    front = st["front"]
    ahead = d > 0
    if pouring:
        shape = dice < np.where(front, 0.46 + 0.1 * st["kick"], 0.15)
        close = np.clip(1.9 - d / 1.25, 0, 1) * ahead  # how nearly it's happening
        strong = np.where(front, 1.0, 0.6) * hold * alive
        bright = shape * ahead * strong
        rgb += c["grey"] * (bright * (1 - close) * 0.40)[:, None]
        vivid = np.where(paint[:, None], c["green"], c["orange"])
        rgb += vivid * (bright * close * (0.62 + 0.3 * st["kick"]))[:, None]
        rgb += c["ash"] * ((dice < 0.25) * ~ahead * strong * 0.5)[:, None]
    else:
        still = np.where(front, 1.0, 0.75) * alive * hold
        rgb += c["grey"] * ((dice < np.where(front, 0.42, 0.22)) * ahead * still * 0.30)[:, None]
        fade = np.clip(1.1 + d / 2.6, 0.25, 1)
        rgb += c["ash"] * ((dice < np.where(front, 0.5, 0.2)) * ~ahead * still * fade * 0.62)[:, None]

    # --- the touch: green just ahead, burnt orange just behind ---
    wide = (0.20 + 0.22 * st["voice"] + 0.15 * st["kick"]) * (1.9 if slash else 1.0)
    touch = alive * np.where(front, 1.0, 0.7) * (0.35 + 0.65 * hold)
    coming, going = ahead & (d < wide), ~ahead & (d > -2.0 * wide)
    if not pouring or slash:
        rgb *= np.where(coming | going, 0.0, 1.0)[:, None]
        rgb += c["green"] * (coming * touch * 0.85)[:, None]
        rgb += c["orange"] * (going * touch * (1 + d / (2.6 * wide)).clip(0, 1) * 0.9)[:, None]

    # A snare throws a second sheet from the far side into the first
    if st["snare"] < 1.1 and pouring and hold > 0.5:
        gap = np.abs(d - 2.5 * (1 - st["snare"] / 1.1))
        slice_ = np.clip(1.5 - gap / 0.10, 0, 1) * np.where(front, 0.9, 0.45) * alive
        rgb *= (1 - slice_)[:, None]
        rgb += c["now"] * slice_[:, None]
    rgb *= s.light

    # --- the sheet itself ---
    if pouring and not slash:
        thick = 0.21 + 0.10 * st["kick"] + 0.35 * np.exp(-st["land"] / 0.7)
        power_ = (0.62 + 0.38 * max(st["kick"], st["voice"])) * (0.3 + 0.7 * hold)
    else:
        thick, power_ = 0.075 + 0.05 * st["voice"], 0.9
    sheet = np.clip((thick - np.abs(d)) / 0.03, 0, 1) * np.where(front, 1.0, 0.6) * f.knob["sheet"]
    sheet = np.minimum(sheet, 1) * power_ * alive * s.hero_light
    rgb *= (1 - np.minimum(1, 1.5 * sheet))[:, None]
    rgb += c["now"] * sheet[:, None]
