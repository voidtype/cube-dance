"""A hand trailed from a rowing boat on a black bay. Nothing shows but what gets touched: five thin streaks of cold
blue-green curl along the lowest edges of the front, and thin out behind into single sparks. The voice is the hand.

On the drop somebody dives, down both sides of the front at once from the middle of the roof, and then there's a
whole swimmer made of sparks: a long body with a bright head, arms thrown wide into the depth on every stroke, going
down one side while a second comes up the other. The bass lifts the glowing water, the kick sends a ripple up from
the floor and the snare is a hand slapping the surface. Then a wave breaks across from left to right, then the two
swim at each other and pass, and then all of it. The second dive starts with the pair meeting. While she sings, five bright fingers spread along the top.
Everything light touches keeps glowing for a moment, and every glow dies spark by spark. Nothing fades smoothly.
"""
import numpy as np

from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Light in the Dark - Etherwood Remix", "artist": "SpectraSoul/Terri Walker", "bpm": 170, "seconds": 259}
SWATCHES = {"deep": "#0028a0", "wake": "#00e8a0", "blue": "#008cff", "ice": "#d0fff2"}


def loop_gap(way, there):
    """How far round the front square, eight units long, from every light to a point."""
    return np.abs((way - there + 4) % 8 - 4)


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    # A trip round the square as the crowd sees it: floor 0-2, right post 2-4, roof 4-6, left post 6-8
    way = np.where(np.abs(x) > np.abs(y), np.where(x > 0, 3 + y, 7 - y), np.where(y < 0, 1 + x, 5 - x)) % 8
    front = z > 0.7
    depth = (1 - z) / 2
    return {
        "hero": Hero("voice", 280, 1200), "score": Score(), "x": x, "y": y, "way": way.astype(np.float32),
        "front": front, "depth": depth.astype(np.float32), "grain": at.grain, "arms": (~front & (z > -0.5)),
        "near": np.where(front, 1.0, 0.3 + 0.25 * (z > 0)).astype(np.float32), "roof": front & (y > 0.7),
        "finger": np.abs(((x / 0.95 + 1) * 2.5) % 1 - 0.5).astype(np.float32),
        "bar": np.clip(((x / 0.95 + 1) * 2.5).astype(int), 0, 4), "posts": front & at.post,
        "up": loop_gap(way, 1.0).astype(np.float32), "down": loop_gap(way, 5.0).astype(np.float32),
        "glow": np.zeros(cube.n, np.float32), "drift": 0.0, "head": 5.0, "ripple": 9.0, "slap": 9.0, "stroke": 0.0,
        "sea": 0.0, "wave": 0.0, "surge": 0.0, "twist": 0.0, "voice": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    x, y, way, front, grain, near = st["x"], st["y"], st["way"], st["front"], st["grain"], st["near"]
    alive, drive, storm, scene = min(1.0, 3 * f.energy), s.drive, s.storm, (s.scene + 2 * (s.drops > 1)) % 4
    go = 0 if f.freeze else 1
    glow = st["glow"]
    if f.discontinuity:
        glow[:] = 0
        st.update(ripple=9.0, slap=9.0, surge=0.0)
    glow *= np.exp(-beats / (3.5 - 2.0 * drive))
    st["ripple"], st["slap"] = st["ripple"] + beats, st["slap"] + beats
    st["surge"] *= np.exp(-beats / 0.8)
    st["voice"] += (h.level * h.shine - st["voice"]) * (1 - np.exp(-beats / 0.35))
    st["sea"] += (ear.rumble - st["sea"]) * (1 - np.exp(-beats / 0.5))
    if ear.kick:
        st["ripple"], st["surge"] = 0.0, 1.0
    if ear.snap:
        st["slap"] = 0.0
        st["stroke"] = 0.0
    st["stroke"] += beats
    diving = s.since < 2.2
    touch = np.zeros_like(glow)

    # --- the hand in the water: five fingers along the floor, curling a little way up the front posts ---
    hand = max(0.0, 1 - 1.6 * storm)
    st["drift"] += go * beats / 16
    if hand > 0.02:
        middle = 1.0 + 1.55 * np.sin(2 * np.pi * st["drift"])
        for i in range(5):
            wag = 0.16 * np.sin(2 * np.pi * (2.3 * st["drift"] + 0.17 * i))
            spot = middle + (i - 2) * (0.36 + 0.12 * st["voice"]) + wag
            size = 0.07 + 0.06 * st["voice"] + 0.03 * (h.since < 0.2)
            hit = loop_gap(way, spot + 0.9 * st["depth"]) < size
            touch = np.maximum(touch, hit * near)
        touch *= hand * alive * (0.75 + 0.25 * st["voice"])

    # --- the dive, then the swimmers ---
    if storm > 0.3:
        if s.drop:
            st["head"] = 1.0
        if diving:
            edge = 4.2 * min(1.0, s.since / 1.8)
            touch = np.maximum(touch, (np.abs(st["down"] - edge + 0.35) < 0.45) * near)
        else:
            st["head"] = (st["head"] + go * beats * (0.55 + 0.9 * st["surge"])) % 8
            reach = 0.9 * np.exp(-st["stroke"] / 0.9)  # arms go out wide, then pull back along the body
            for k in range(2):
                sign = -1 if k and scene == 2 else 1
                head = st["head"] * sign + 4 * k * (scene != 2) + 2 * k * (scene == 2)
                behind = ((head - way) * sign + 4) % 8 - 4
                body = (behind > 0) & (behind < 0.95) & front
                arms = (np.abs(behind - 0.35 + reach * 0.4) < 0.17 + 0.2 * reach) & st["arms"] & (st["depth"] < 0.25 + 0.7 * reach)
                legs = (behind > 0.95) & (behind < 1.55) & front & (grain < 0.35 + 0.4 * st["surge"])
                if scene == 1:
                    body, arms, legs = body & (behind < 0.4), arms & False, legs & False
                touch = np.maximum(touch, np.maximum(body, np.maximum(0.8 * arms, 0.8 * legs)))

    # --- the kick: a ripple up from the floor. The snare: a slap on both posts, spray flying apart ---
    beat = drive * (0.45 + 0.55 * storm) * (0.3 if diving else 1.0)
    if st["ripple"] < 1.6:
        ring = np.abs(st["up"] - 0.25 - 2.8 * st["ripple"] ** 0.75) < 0.2
        touch = np.maximum(touch, ring * near * beat * (1 - 0.45 * st["ripple"]))
    if st["slap"] < 1.0:
        far = np.abs(y - 0.25)
        spray = st["posts"] & (far < 0.12 + 0.75 * st["slap"]) & (far > 0.9 * st["slap"] - 0.12) & (grain < 1.0 - 0.6 * st["slap"])
        touch = np.maximum(touch, spray * beat)

    # --- a wave that breaks from left to right ---
    st["wave"] = (st["wave"] + go * beats / 8) % 1.0
    if storm > 0.4 and scene in (1, 3) and not diving:
        crest = -1.5 + 3.2 * st["wave"]
        lean = x + 0.35 * y * np.sin(np.pi * st["wave"])
        back = crest - lean
        surf = (back > 0) & (back < 0.5) & (grain < 1.05 - 1.3 * back)
        touch = np.maximum(touch, surf * near * (0.9 if scene == 1 else 0.7))

    np.maximum(glow, touch, out=glow)

    # --- draw it: a glow is so many sparks, each one simply on or off ---
    lit = (grain < glow * 1.25) * glow
    twinkle = 0.75 + 0.25 * np.sin(2 * np.pi * (grain * 37 + s.ear.beats * 0.25 + st["drift"] * 8))
    fresh = np.clip(glow * 2 - 0.8, 0, 1)[:, None]
    rgb += (lit * twinkle * (0.65 + 0.35 * drive))[:, None] * (c["blue"] + (c["wake"] - c["blue"]) * fresh)
    rgb += (touch * touch * (0.3 + 0.35 * storm))[:, None] * c["ice"]

    # --- the water itself glows when the bass moves it ---
    top = -1.0 + (0.25 + 0.75 * st["sea"]) * drive * (0.6 + 0.4 * storm) + 0.12 * np.sin(3 * x + 2 * np.pi * st["drift"] * 6)
    under = (y < top) & (grain > 0.45)
    rgb += (under * near * drive * (0.25 + 0.55 * st["sea"]) * (0.3 if diving else 1.0))[:, None] * c["deep"]
    rgb *= s.light

    # --- the voice over the beat: five fingers spread along the roof ---
    sing = st["voice"] * storm * (not diving)
    if sing > 0.05:
        height = 0.10 + 0.32 * sing * np.array([0.7, 0.95, 1.0, 0.95, 0.75])[st["bar"]]
        hands = st["roof"] & (st["finger"] < height)
        rgb[st["roof"]] *= 1 - 0.8 * sing
        rgb += (hands * sing * s.hero_light)[:, None] * c["ice"]
