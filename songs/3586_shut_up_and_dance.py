"""The box on the venue wall that cuts the power if you go over. The right front post is a stack of lamps: green low
down, amber at chest height, one mean red at the top. It bounces with the bass while the crowd, violet blocks bobbing
along the floor, creeps up on it. It touches red: total black for two beats, then a sulky green again. At the drop
somebody throws a coat over it. That post goes dark, and the other three rocket past red into blistering white-violet
and spill along the roof, with one red eye glaring out from under the coat.

The bass is the hero and it drives the lamps. Kicks throw the crowd in the air and send the rockets up.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shut Up & Dance (Pleasurekraft Remix)", "artist": "Eric Sneo Feat. Chris The Voice", "bpm": 126.0,
        "seconds": 432}
SWATCHES = {"green": "#12e03a", "amber": "#ff9a00", "red": "#ff0a0a", "hot": "#e6d8ff", "violet": "#7a2cff",
            "crowd": "#4a18d8"}
LAMPS = 12


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T.astype(np.float32)
    axis = np.abs(np.stack((x, y, z), 1)).argmin(axis=1)
    up = np.clip((y + 1.1) / 2.2, 0, 0.9999)
    post = (np.abs(x) > 0.7) & (np.abs(z) > 0.7)
    lamp = np.floor(up * LAMPS)
    # How far the roof is from its nearest rocket post, measured along its own edge
    roof = (y > 0.72) & ~post
    along = np.where(axis == 0, x, z)
    side = np.where(axis == 0, z, x)
    run = 1 - np.abs(along)
    # The ends that would come from the covered post stay dark
    dark = (along > 0) & (side > 0)
    # The crowd: blocks round the floor, numbered away from the box
    away = np.abs(x - 1) / 2 + np.abs(z - 1) / 2
    block = np.floor(away * 9)
    return {"hero": Hero("bass", 45, 220), "score": Score(), "at": g, "x": x, "y": y, "z": z, "up": up, "post": post,
            "lamp": lamp, "slot": (up * LAMPS) % 1.0 < 0.70, "box": post & (x > 0) & (z > 0), "front": z > 0.7,
            "colour": np.where(lamp < 6, 0, np.where(lamp < LAMPS - 1, 1, 2)), "roof": roof, "run": run, "dark": dark,
            "floor": (y < -0.72) & ~post, "block": block, "gap": (away * 9) % 1.0 < 0.66, "away": away,
            "odd": block % 2 == 1, "push": 0, "cut": 0.0, "sulk": 0.0, "level": 0.2, "over": 0.0, "rockets": [],
            "coat": 9.0, "flash": 0.0}


def fresh(v):
    v["rockets"].clear()
    v.update(push=0, cut=0.0, sulk=0.0, level=0.2, over=0.0, coat=9.0, flash=0.0)


def render(f, rgb):
    v, c, h, g = f.state, f.colour, f.state["hero"], f.state["at"]
    s = v["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        fresh(v)
    alive = min(1.0, 3 * f.energy)
    thump, crack = ear.thump, ear.crack

    def ease(name, to, up, down=None):
        v[name] += (to - v[name]) * (1 - np.exp(-beats / (up if to > v[name] else down or up)))

    if s.drop:
        v.update(coat=0.0, cut=0.0, sulk=0.0, push=0)
        v["rockets"].clear()
    raging = s.storm > 0.65
    ease("over", float(raging), 0.12, 2.0)
    m = v["over"]
    v["coat"] += beats
    v["cut"], v["sulk"] = max(0.0, v["cut"] - beats), max(0.0, v["sulk"] - beats)

    # --- how near the line they are ---
    if ear.beat and not raging and v["cut"] <= 0:
        v["push"] += 1
        if v["push"] >= 32 and s.togo > 12:  # over it. Click.
            v.update(push=0, cut=2.0, sulk=6.0)
    near = min(1.0, v["push"] / 32)
    # The last bars before the coat: everyone crouches
    crouch = np.clip((s.togo - 1) / 7, 0, 1) if s.togo < 8 else 1.0
    goal = 0.10 + 0.50 * near + (0.16 + 0.22 * near) * h.level + 0.14 * thump * near
    if v["push"] >= 31:
        goal = 1.0
    if v["sulk"] > 0:
        goal = 0.09 + 0.08 * h.level
    ease("level", goal * (0.3 + 0.7 * crouch), 0.10, 0.45)
    power = 0.0 if v["cut"] > 0 and not raging else 1.0
    lit = v["level"] * LAMPS
    tones = np.stack((c["green"], c["amber"], c["red"]))[v["colour"]]

    # --- the crowd on the floor ---
    drums = max(s.drive, 0.35)
    bob = np.where(v["odd"], thump, 1 - thump) if not raging else thump
    pressed = v["block"] < 3 + 15 * max(near, m)  # they fill in towards the box and back round the room
    dancers = v["floor"] * v["gap"] * pressed * (0.14 + 0.66 * bob * drums)
    rgb += c["crowd"] * (dancers * power * crouch * alive * (1 - 0.35 * m))[:, None]
    # Hands: up the bottom of the other posts on a kick, higher the closer they get
    others = v["post"] & ~v["box"]
    if m < 0.99:
        hands = others * v["slot"] * (v["up"] < 0.10 + (0.15 + 0.40 * near) * thump * drums + 0.12 * near)
        rgb += c["violet"] * (hands * 0.75 * power * crouch * alive * (1 - m))[:, None]
        # and the snare whistles across the front of the roof towards the box
        whistle = v["roof"] & v["front"] & (np.abs(v["x"] - 0.9 + 1.8 * crack) < 0.16)
        rgb += c["hot"] * (whistle * crack * s.drive * power * crouch * alive * (1 - m))[:, None]

    # --- past red ---
    if m > 0.01:
        part = s.scene % 3
        climb = min(1.0, v["coat"] / 0.8)  # they go off like fireworks, once
        if ear.beat or ear.kick:
            v["rockets"] = v["rockets"][-3:] + [0.0]
        v["rockets"] = [r + beats * 1.15 for r in v["rockets"] if r < 2.2]
        up, run = v["up"], v["run"]
        beyond = others & (up < climb)
        # The post itself: white on the front one, hollow slots of violet behind it
        base = beyond * np.where(v["front"], 0.42 + 0.38 * h.level, 0.40 * v["slot"])
        rgb += c["violet"] * (base * m * alive)[:, None]
        spill = v["roof"] & ~v["dark"]
        for r in v["rockets"]:
            nose = others & (up < r) & (up > r - 0.42)
            rgb += c["hot"] * (nose * m * alive * 1.1)[:, None]
            if r > 1:  # over the top and out along the roof
                out = spill & (run < (r - 1) * 1.05) & (run > (r - 1) * 1.05 - 0.45)
                rgb += c["hot"] * (out * m * alive * (1.6 - 0.6 * r))[:, None]
        far = 0.16 + 0.30 * h.level + 0.25 * crack
        rgb += c["violet"] * ((spill & (run < far)) * 0.55 * climb * m * alive)[:, None]
        if part == 1 or s.drops > 2:  # later the whole roof line arcs over on the snare
            arc = v["roof"] & v["front"] & (np.abs(np.abs(v["x"]) - 1 + crack) < 0.14)
            rgb += c["hot"] * (arc * crack * m * alive)[:, None]
        if part == 2:  # and the crowd goes white from the feet up
            rgb += c["hot"] * ((v["floor"] & v["gap"] & v["front"]) * thump * 0.8 * m * alive)[:, None]

    rgb *= s.light

    # --- the box, last ---
    box = v["box"]
    rgb *= (1 - box)[:, None]
    covered = max(0.0, 1 - v["coat"] / 1.5) if raging else 1 - m  # the coat's hem comes down
    if raging:
        lit = LAMPS
    show = box & v["slot"] & (v["lamp"] < lit) & (v["up"] < covered + 0.001)
    glow = 0.55 + 0.45 * max(h.level, thump)
    top = v["lamp"] >= np.floor(lit) - 0.5
    rgb += tones * (show * np.where(top, 1.25, 0.85) * glow * power * alive * s.hero_light)[:, None]
    # Its empty lamps can just be made out, so everybody can see how far there is to go
    rgb += c["red"] * ((box & (v["lamp"] == LAMPS - 1)) * 0.16 * power * alive * s.hero_light * (1 - m))[:, None]
    if m > 0.3:  # under the coat, furious
        eye = box & (np.abs(v["up"] - 0.62) < 0.05)
        rgb += c["red"] * (eye * (0.45 + 0.75 * thump) * m * alive)[:, None]
