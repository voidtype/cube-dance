"""A vogue ball on a wireframe. The floor rails are the runway: footlights run to the vanishing
point and two heels stamp down it, left, right, left. Every snare strikes a POSE: one bent
fuchsia figure of leg, spine and arm snaps out from a corner and freezes, white gloves at its tips.

The bass is the fan. It hinges on the model's own post and every note cracks it open into gold
pleats, then it folds. Cameras pop alone in dark corners. In the breakdown the runway goes out and
only a sequinned cape hangs in the air, lifting its hem on each note; later a thin chartreuse hem, the
rival waiting in the wings, sways against it. The first drop is a death drop: the figure hits the floor and
gold bursts across it. The second is a twirl: a pleated skirt flies up the posts with a white hem, falls,
and is kicked up again by every bass note, later over a fuchsia petticoat that spins the other way. The
third is a battle: the rival answers from the far corner, and where the fans cross it's white. Before it she
poses with her own reflection in the opposite corner. It ends as a duet, both posing at once with their two hems swinging through each other.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, cone, inside, skin, turned

API = 1
SONG = {"title": "WERK", "artist": "Pirapus", "bpm": 174, "seconds": 183}
SWATCHES = {"fuchsia": "#ff0560", "gold": "#ffa018", "acid": "#a8ff00", "flash": "#e4efff", "foot": "#5a48ff"}
KNOBS = {"fan": Knob(1.0, 0, 1.5), "cameras": Knob(1.0, 0, 1.5)}
PADS = {"pose": Pad("fire", "fuchsia"), "camera": Pad("fire", "flash")}

# Limbs from the corner the model stands in: x is 4, up is 2, z is 1. (from, to, how far, starts after)
POSES = [
    [(0, 2, 1, 0), (2, 6, .7, 1), (0, 1, .5, 0)],                 # hand out, leg out
    [(0, 2, 1, 0), (2, 6, 1, 1), (2, 3, 1, 1)],                   # both arms wide
    [(0, 2, 1, 0), (2, 3, 1, 1), (3, 1, .55, 2)],                 # wrist hanging
    [(0, 4, 1, 0), (4, 6, 1, 1), (6, 7, .6, 2)],                  # lunge, then reach back
    [(0, 2, .5, 0), (0, 4, 1, 0), (0, 1, 1, 0)],                  # the dip
    [(0, 2, 1, 0), (2, 6, 1, 1), (6, 4, .45, 2), (0, 1, .6, 0)],  # hand on hip
]
DIP, WIDE = 4, 1


def skirt(xyz, yaw, tilt, flare, deep):
    """A cone hung from the top of the cube: its cloth, its hem and the angle round it."""
    spread = .7 + 1.7 * flare   # flat out it reaches the top of the posts, at rest only the floor
    p = turned(xyz * [1, -1, 1], yaw, tilt, 0, (0, -1.25, 0))
    d = cone(p, spread) / np.hypot(1, spread)
    return inside(np.abs(d + deep) - deep) > .5, np.abs(d) < .05, np.arctan2(p[:, 2], p[:, 0])


def setup(cube):
    p = Place(cube)
    figure = np.full((4, len(POSES), cube.n), 99, np.float32)
    glove = np.zeros_like(figure)
    pleat = np.zeros((4, cube.n), np.float32)
    for i, base in enumerate((0, 1, 5, 4)):
        for j, limbs in enumerate(POSES):
            for a, b, far, after in limbs:
                leds, d = cube.route(base ^ a, base ^ b)
                on = d <= far
                figure[i, j, leds[on]] = np.minimum(figure[i, j, leds[on]], after + d[on])
                if far < 1 or (a, b) == (2, 3):
                    glove[i, j, leds[on & (d > far - .13)]] = 1
        c = cube.corner_xyz[base]
        pleat[i] = np.arctan2(np.abs(cube.xyz[:, 2] - c[2]), np.abs(cube.xyz[:, 0] - c[0])) / (np.pi / 2)
        pleat[i][np.hypot(cube.xyz[:, 0] - c[0], cube.xyz[:, 2] - c[2]) < 0.45] = -9
    floor, low = cube.xyz01[:, 1] < 0.09, cube.xyz01[:, 1]
    return {
        "hero": Hero("bass"), "score": Score(), "at": p, "xyz": np.array(cube.xyz), "low": low,
        "figure": figure, "glove": glove, "pleat": pleat, "floor": floor,
        "lens": [(p.gaps[:, i] < 0.17).astype(np.float32) for i in range(8)],
        "rng": cube.rng, "base": 0, "pose": 0, "age": 99.0, "turn": 0, "open": 0.0, "side": 1,
        "pops": [], "wait": 0.0, "step": 0, "foot": 9.0, "run": 0.0, "sway": 0.0, "spin": 0.0, "float": 0.0,
        "kick": 0.0, "flare": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, xyz = st["hero"], st["at"], st["xyz"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, 0.0 if f.freeze else f.dt / s.span
    if f.discontinuity:
        st["pops"].clear()
        st.update(age=99.0, open=0.0, foot=9.0, float=0.0, kick=0.0, flare=0.0)
    alive = min(1.0, 4 * f.energy)
    st["age"] += beats
    st["foot"] += beats
    st["run"] += beats * (1 if s.storm < .5 else 2)
    st["sway"] += beats / 16
    st["spin"] += beats * (0.45 + 0.3 * h.level)
    st["wait"] -= beats
    calm = float(np.clip((s.calm - 3) / 5, 0, 1))
    if s.drop:
        st["float"] = 0.0   # the cape is gone the moment it lands
    st["float"] += (calm - st["float"]) * (1 - np.exp(-beats / 2))
    act = min(s.drops - 1, 2)   # -1 before the first, then solo, skirt, battle
    storm, raging = s.storm, s.storm > .5
    dance = float(np.clip((storm - .6) / .15, 0, 1))   # only a real chorus, not the build after it
    twirl, duet = act == 1 and dance > 0, act == 2 and dance > 0 and s.scene >= 2 and s.since > 60
    # The skirt is thrown up by each bass note and falls back under its own weight
    st["kick"] = 1.6 if s.drop or s.drops and s.since < 2 else max(st["kick"], .95) if h.note else st["kick"] * np.exp(-beats / 1.5)
    st["flare"] += (st["kick"] - st["flare"]) * (1 - np.exp(-beats * (40 if s.since < 1 else 7)))

    # --- the runway: two floor rails, and a new direction every eight bars -------------------
    flip = s.scene % 2
    along, side = (g.x, g.z) if flip else (g.z, g.x)
    rail = st["floor"] & (np.abs(side) > .8)
    dash = ((along * 3 - st["run"] * .5) % 1 < .22) & rail
    rgb += (dash * (0.95 * alive * (1 - st["float"]) * (1 - .5 * storm)))[:, None] * c["foot"]
    if ear.beat:
        st["step"] += 1
        st["foot"] = 0.0
    if st["foot"] < 1.5 and s.since > 2:
        n = st["step"]
        where = -0.85 + 1.7 * (n % 8) / 7
        shoe = rail & (np.abs(along - where) < .17) & (side * (1 if n % 2 else -1) > 0)
        rgb += (shoe * (alive * np.exp(-1.2 * st["foot"])))[:, None] * c["flash"]

    # --- the cape, alone in the breakdown ------------------------------------------------------
    if st["float"] > .02:
        a = 2 * np.pi * st["sway"]
        p = turned(xyz * [1, -1, 1], .5 * a, .42 * np.sin(a), .35 * np.cos(.7 * a), (0, -1.7, 0))
        spread = .56 + .10 * np.sin(1.3 * a) + .38 * min(1.0, st["flare"])
        spread *= .6 + .4 * f.knob["fan"]
        cloth = np.abs(cone(p, spread) / np.hypot(1, spread) + .16) < .16
        sequin = np.clip(np.sin(2 * np.pi * (g.grain * 9 + st["sway"] * (2 + 3 * g.grain))) * 1.6 - .5, 0, 1)
        glow = cloth * (.16 + 1.2 * sequin) * st["float"] * alive * (.5 + .5 * h.level)
        rgb += glow[:, None] * (c["gold"] * (1 - g.up[:, None]) + c["fuchsia"] * g.up[:, None])
        wings = float(np.clip((s.calm - 40) / 8, 0, 1)) * st["float"] * alive
        if wings > .02:   # the rival, only a hem
            p = turned(xyz * [1, -1, 1], -.5 * a, -.5 * np.sin(a), .3, (0, -1.7, 0))
            line = np.abs(cone(p, .95) / np.hypot(1, .95)) < .06
            rgb[line] = c["acid"] * (wings * (.35 + .5 * h.level))
            rgb[line & cloth] = c["flash"] * wings

    flare = st["flare"] * (.3 + .7 * f.knob["fan"])   # the fan knob opens and shuts the skirts too
    # --- the skirt of the second drop, and the two hems of the last duet ---------------------------
    if twirl:
        burst = min(1.0, np.exp(-.45 * (s.since - 2)))
        way = -1 if s.scene == 1 else 1
        cloth, hem, angle = skirt(xyz, way * st["spin"], .34, flare, .2 + .5 * burst)
        gold = cloth & (np.sin(5 * angle) > -1.3 * burst)   # one solid sheet as it lands, then it breaks into pleats
        power = alive * dance * max(burst, .5 + .5 * h.level)
        rgb[gold] = c["gold"] * power
        if s.scene >= 2 and s.since > 60:
            cloth, _, angle = skirt(xyz, -st["spin"], -.45, .55 * (.3 + .7 * f.knob["fan"]) * max(0.0, 1 - .6 * st["flare"]), .2)
            under = cloth & (np.sin(5 * angle) > 0)
            rgb[under] = c["fuchsia"] * power
            rgb[under & gold] = c["flash"] * power
        rgb[hem] = c["flash"] * (alive * dance * max(burst, .35 + .65 * h.level))
    elif duet:
        hers, _, _ = skirt(xyz, st["spin"], .5, .75 * flare, .09)
        his, _, _ = skirt(xyz, st["spin"] + np.pi, .5, .75 * flare, .09)
        power = alive * dance * (.4 + .6 * h.level)
        rgb[hers] = c["gold"] * power
        rgb[his] = c["acid"] * power
        rgb[hers & his] = c["flash"] * power

    # --- cameras in the dark ---------------------------------------------------------------------
    if f.pad["camera"].pressed or (ear.crack > .75 or ear.air > .8) and st["wait"] <= 0 and alive > .3:
        st["wait"] = float(st["rng"].choice([1.5, 2.5, 3.0])) if raging else 2.0
        st["pops"].append([int(st["rng"].integers(8)), 0.0])
    for pop in st["pops"]:
        rgb += (st["lens"][pop[0]] * (f.knob["cameras"] * .9 * np.exp(-5 * pop[1])))[:, None] * c["flash"]
        pop[1] += beats
    st["pops"] = [q for q in st["pops"] if q[1] < 1]

    # --- strike a pose ------------------------------------------------------------------------------
    if s.drop:
        st.update(pose=WIDE if act == 1 else DIP, age=0.0, turn=0, open=1.0)
        if act == 1:
            st["base"] = 3   # she steps to the front post, arms out over the gold skirt
    elif ((ear.snap and st["age"] > 1.6 or ear.beat and st["age"] > 2.7) and s.since > 2.5 and s.drive > .3
          or st["age"] > 4 and s.drops and st["float"] < .3 and s.light > .9) or f.pad["pose"].pressed:
        st["turn"] += 1
        st["pose"] = (st["pose"] + 1 + int(st["rng"].integers(len(POSES) - 1))) % len(POSES)
        st["age"] = 0.0
        if st["turn"] % 4 == 0:
            st["base"] = (st["base"] + 1) % 4
    rgb *= s.light
    reach = 3.2 * (1 - np.exp(-9 * st["age"]))
    build = act == 1 and s.since > 100 and not twirl and s.togo < 90   # the last build: she holds it in a mirror
    low = .6 if build else .3 + .3 * dance + (.2 * (1 - dance) if s.drops else 0)
    stay = 1 - st["float"] if s.drops else 0.0   # a gap in the beat never drops the pose, only the cape does
    hold = (low + ((.75 if build else 1) - low) * np.exp(-1.1 * st["age"])) * np.clip(5 - st["age"], stay, 1) * alive * s.light
    rival = act == 2 and st["turn"] % 2 == 1
    me = (st["base"] + 2 * rival) % 4
    body = st["figure"][me, st["pose"]] < reach
    if hold > .01:
        look = c["acid"] if rival else c["fuchsia"]
        rgb[body] = look * hold
        rgb[body & (st["glove"][me, st["pose"]] > 0)] = c["flash"] * hold
        if build:   # her reflection
            twin = st["figure"][(me + 2) % 4, st["pose"]] < reach
            rgb[twin] = c["fuchsia"] * hold
            rgb[twin & (st["glove"][(me + 2) % 4, st["pose"]] > 0)] = c["flash"] * hold
        if duet:   # the same pose at the same moment, corner to corner
            you = (me + 2) % 4
            body = st["figure"][you, st["pose"]] < reach
            rgb[body] = (c["fuchsia"] if rival else c["acid"]) * hold
            rgb[body & (st["glove"][you, st["pose"]] > 0)] = c["flash"] * hold

    if act == 2 and s.since < 2.5:  # the battle opens with both of them down
        rgb[st["figure"][(st["base"] + 2) % 4, DIP] < reach] = c["acid"] * hold

    # --- death drop: the hem of the cape bursts over the floor and climbs the far posts -------------
    if s.since < 5 and act != 1:
        base = f.cube.corner_xyz[(0, 1, 5, 4)[st["base"]]]
        out = np.linalg.norm(xyz - base, axis=1) - 1.1 - 3.9 * (1 - np.exp(-1.1 * s.since))
        wave = (out < 0) & (out > (-.75 if act == 2 else -.8)) & ~body   # hard against the figure, never over it
        if act == 2:
            wave &= st["figure"][(st["base"] + 2) % 4, DIP] >= reach
        rgb[wave] = (c["acid"] if act == 2 else c["gold"]) * min(1.0, 5 - s.since)

    # --- the hero: a fan that cracks open on every bass note ------------------------------------------
    if h.note:
        st["side"] = -st["side"]
        st["open"] = 1.0
    st["open"] = max(st["open"] * np.exp(-beats / .9), .75 * h.level * h.shine)
    size = st["open"] * f.knob["fan"] * (1 - st["float"])
    if size > .05 and not twirl and s.since > 1:
        def fan(i, way):
            q = st["pleat"][i] if way > 0 else 1 - st["pleat"][i]
            ribs = (q * 5) % 1 < .55
            return (q > 0.02) & (q < .15 + .85 * size) & (q < 1.01) & ribs & ((g.up > .5) if way > 0 else (g.up < .5))
        a = fan(st["base"], st["side"])
        bright = (.3 + .7 * size) * alive * s.hero_light * (.45 + .55 * max(storm, s.drive)) * (.7 + .3 * dance)
        rgb[a] = c["gold"] * bright
        if act == 2 and not duet:   # in the duet the two hems answer instead
            b = fan((st["base"] + 2) % 4, st["side"])
            rgb[b] = c["acid"] * bright
            rgb[a & b] = c["flash"] * bright
    np.clip(rgb, 0, 1, out=rgb)
