"""A pangolin saying no. Overlapping bronze plates, bright at the lip and dark underneath, walk softly round the
rim of the front. When the drums come it curls up until the plates close the whole frame into one ball. A wide
tawny paw with four toes slaps the front posts, first one side and then the other, and every slap rolls the ball
back the other way. The voice runs along the plates as a gold sheen.
Before the drop the paw presses the ball down to almost nothing. At the drop the paw is gone, the ball springs
open to full size and every plate lifts on the bass to show cold jade beneath. In the later drops there's more
jade than bronze, and it uncurls into two that chase each other round."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Refusal - Alix Perez Remix", "artist": "Zero T, Steo", "bpm": 172, "seconds": 279}
SWATCHES = {"bronze": "#b8580c", "lip": "#ffc46b", "jade": "#00d98b", "tawny": "#ff6a1a", "claw": "#fff0dc"}
KNOBS = {"jade": Knob(1.0, 0.2, 1.4)}
PADS = {"paw": Pad("fire", "tawny"), "lift": Pad("hold", "jade")}
PLATES = 3  # to each side of the frame


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Once round the rim as the crowd sees it, 0-4: floor, right post, top, left post
    side = np.argmax(np.stack((-y, x, y, -x)), axis=0)
    q = np.choose(side, ((x + 1) / 2, 1 + (y + 1) / 2, 2 + (1 - x) / 2, 3 + (1 - y) / 2))
    deep = (np.abs(x) > 0.68) & (np.abs(y) > 0.68) & (np.abs(z) < 0.7)
    q = np.where(deep, np.round(q) % 4, q).astype(np.float32)
    front, back = z > 0.68, z < -0.68
    h = ((y + 1) / 2).astype(np.float32)
    toe = np.clip((0.36 - np.abs(h * 5.2 - 0.6 - np.round(np.clip(h * 5.2 - 0.6, 0, 4)))) * 9, 0, 1)
    return {
        "voice": Hero("voice", 300, 1100), "bass": Hero("bass"), "score": Score(),
        "q": q, "h": h, "front": front, "back": back, "deep": deep, "d": ((1 - z) / 2).astype(np.float32),
        "seen": np.where(front, 1.0, np.where(back, 0.45, 0.6)).astype(np.float32),
        "right": front & (x > 0.68), "left": front & (x < -0.68), "toe": toe.astype(np.float32),
        "top": (front & (y > 0.68)), "x": x.astype(np.float32),
        "roll": 0.0, "speed": 0.0, "way": 1.0, "at": 0.5, "long": 1.3, "kick": 0.0, "snap": 0.0,
        "paw": 0.0, "paw_side": 0, "open": 0.0, "sheen": 0.0, "press": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    voice, bass = st["voice"], st["bass"]
    s = st["score"].follow(f, voice)
    ear, q, d = s.ear, st["q"], st["d"]
    bass.hear(f.audio, ear, f.dt, s.span)
    beats = f.dt / s.span

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    if f.discontinuity:
        st.update(paw=0.0, open=0.0, press=0.0, speed=0.0)
    alive = min(1.0, 3 * f.energy)
    drive = s.drive * alive
    storm = float(np.clip((s.storm - 0.62) / 0.25, 0, 1)) * alive
    lifted = max(storm, float(f.pad["lift"].held))
    pressing = float(np.clip(1 - s.togo / 14, 0, 1)) if s.since > 4 else 0.0
    later, scene = s.drops >= 2, s.scene % 4
    pair = storm > 0.5 and scene == 2

    # --- what the sounds do
    hit = ear.kick or s.drop
    st["kick"] = 1.0 if hit else st["kick"] * np.exp(-beats / 0.75)
    st["snap"] = 1.0 if ear.snap else st["snap"] * np.exp(-beats / 0.6)
    if hit:
        st["speed"] += 0.55 * max(drive, storm)
    slap = f.pad["paw"].pressed or ear.snap and drive > 0.4 and storm < 0.5 and pressing == 0
    if slap:
        st["paw"], st["paw_side"] = 1.0, 1 - st["paw_side"]
        st["way"] = 1.0 if st["paw_side"] else -1.0
        st["speed"] = 1.1
    st["paw"] *= np.exp(-beats / 1.1)
    if s.drop:
        st["long"], st["speed"], st["paw"], st["way"] = 4.6, 2.0, 0.0, -st["way"]
    st["speed"] *= np.exp(-beats / 1.0)
    st["roll"] = (st["roll"] + st["way"] * beats * (0.10 + st["speed"] + 0.25 * storm) * alive) % 4096
    st["at"] = (st["at"] + beats * (0.035 + (0.16 if pair else 0.0)) * (1 - pressing)) % 4
    if pressing > 0:  # held down in the middle of the floor
        away = (st["at"] - 0.5 + 2) % 4 - 2
        st["at"] = (st["at"] - away * (1 - np.exp(-beats / 2))) % 4
    size = 4.6 if (drive > 0.45 and (s.drops or s.opened > 56)) or storm > 0.3 else 1.5 + 0.5 * voice.level
    if pair:
        size = 1.35
    if pressing > 0:
        size = 0.5 + 3.6 * (1 - pressing) ** 1.5
    ease("long", size, 2.0, 1.2)
    ease("press", pressing, 0.6, 0.15)
    ease("open", lifted * (0.25 + 0.55 * bass.level + 0.35 * st["kick"]), 0.12, 0.45)
    ease("sheen", voice.level * voice.shine, 0.4, 1.0)

    # --- the plates
    count = 2 if pair else 1
    apart = 4 / count
    dq = (q - st["at"] + apart / 2) % apart - apart / 2  # from the middle of the animal
    half = st["long"] / 2
    body = np.clip((half - np.abs(dq)) * 14, 0, 1)
    # in one scene the ball behind turns the other way
    turn = np.where(st["front"], 1.0, -1.0) if storm > 0.5 and scene == 1 else 1.0
    phase = (q * PLATES - st["roll"] * turn + d * 2.5) % 1  # 0 at the lip
    plate = np.floor(q * PLATES - st["roll"] * turn + d * 2.5)
    odd = plate % 2
    gap = st["open"] * (0.75 if later else 0.52) * (0.75 + 0.25 * np.where(odd > 0, st["snap"], 1.0))
    cover = np.clip((0.70 - phase) * 16, 0, 1) * np.clip((phase - gap) * 16, 0, 1)
    shade = np.clip(1 - (phase - gap) / 0.7, 0, 1)
    # round the back only every other plate, and none at all until the drop
    seen = st["seen"] * body * np.where(st["front"], 1.0, (odd > 0) * np.where(st["back"], storm, 1.0))
    # behind and between, only the lips of the plates show
    solid = np.where(st["front"], 1.0, (shade > 0.62) * 1.0)
    strength = 0.38 + 0.30 * st["kick"] * max(drive, 0.3) + 0.25 * storm
    bronze = cover * shade ** 1.5 * solid * seen * strength * 1.5
    lip = cover * np.clip((shade - 0.80) * 12, 0, 1) * seen * (0.35 + 0.45 * st["kick"] * drive + 0.2 * storm)
    # the voice runs along them
    if st["sheen"] > 0.02:
        where = (0.5 + 4 * voice.pitch + 0.05 * f.t) % 4
        near = np.abs((q - where + 2) % 4 - 2)
        lip += cover * np.clip(1.3 - near / 0.55, 0, 1) * seen * st["sheen"] * 0.9 * (1 - 0.5 * storm)
    # head and tail, while it isn't a ball
    if st["long"] < 3.9:
        nose = np.clip((0.07 - np.abs(dq - half + 0.04)) * 30, 0, 1) * st["front"]
        lip += nose * 0.9
        bronze *= np.clip(0.35 + (dq + half) / max(half, 0.1), 0, 1)
    # --- jade, under the lifted edge
    under = np.clip((gap - phase) * 16, 0, 1) * np.clip(phase * 30, 0, 1)
    jade = under * seen * (0.55 + 0.5 * bass.level + 0.45 * st["kick"]) * (st["open"] > 0.03)

    # --- the paw: four toes across a front post, or both pressing down from the top
    paw = np.zeros(f.cube.n, np.float32)
    claw = paw.copy()
    if st["paw"] > 0.03 and storm < 0.9:
        post = st["right"] if st["paw_side"] else st["left"]
        reach = post * (0.35 + 0.65 * st["paw"]) * (1 - storm)
        away = 1 - st["x"] if st["paw_side"] else 1 + st["x"]
        arm = st["top"] * np.clip((0.75 * st["paw"] - away) * 14, 0, 1) * (1 - storm)
        paw += np.maximum(st["toe"] * reach, arm * 0.8) * np.minimum(1, st["paw"] * 1.6)
        claw += st["toe"] ** 6 * reach * np.clip(st["paw"] * 2.5 - 1.4, 0, 1)
        hide = post | (arm > 0.1)
        bronze *= 1 - hide * min(1.0, st["paw"] * 2)
        lip *= 1 - hide * min(1.0, st["paw"] * 2)
    if st["press"] > 0.02 and storm < 0.5:
        low = 1.02 - 0.85 * st["press"]  # comes down the posts on both sides
        both = (st["right"] | st["left"]) * np.clip(1 - np.abs(st["h"] - low) / 0.17, 0, 1) ** 0.5
        paw += both * st["toe"] * 0.75 * min(1.0, st["press"] * 3)

    glow = alive * (1 - 0.45 * st["press"])
    rgb += c["bronze"] * (np.minimum(bronze, 1.4) * glow)[:, None]
    rgb += c["lip"] * (np.minimum(lip, 1.2) * glow)[:, None]
    rgb += c["tawny"] * (np.minimum(paw, 1.2) * glow)[:, None]
    rgb += c["claw"] * (np.minimum(claw, 1.0) * glow)[:, None]
    rgb *= s.light
    rgb += c["jade"] * (np.minimum(jade, 1.4) * f.knob["jade"] * alive * s.hero_light)[:, None]
    f.light("paw", c["tawny"], 0.3 + 0.7 * st["paw"])
    f.light("lift", c["jade"], 0.3 + 0.7 * min(1.0, st["open"]))
