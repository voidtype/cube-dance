"""A narrowboat waiting in a lock. Black water with violet glints climbs the posts a notch a beat, lifting a plum hull
and its cream cabin lights, and a crack of morning shows between the shut gates across the top of the front. On the
drop the water is level: the gates swing open from the middle and gold pours down the whole length of the pound towards
the crowd, over the front and down the posts, one surge a beat. Then other boats slide by, the lock fills with gold and
empties again, and the gates themselves beat time.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Diversion (Original Mix)", "artist": "KiNK", "bpm": 125.0, "seconds": 399}
SWATCHES = {"water": "#3b18c8", "plum": "#b0107a", "cream": "#ffe9c4", "gold": "#ffae0c", "dawn": "#ff7a10"}


def setup(cube):
    g = Place(cube)
    ax, ay, az = np.abs(g.x), np.abs(g.y), np.abs(g.z)
    along_x = (ax < ay) & (ax < az)
    front = g.z > 0.6
    # How far the light has come down the pound: from the far gates (0) along the sides (1) to the front (2)
    flow = np.where(g.post, np.where(front, 1.0 + (1 - g.y) / 2, 0.5 - g.y / 2),
                    np.where(along_x, np.where(front, 2.0 - ax, ax - 1.0), (g.z + 1) / 2))
    # A gate leaf shut lies along the front, open it lies along the side. 0 is the middle, 1 the hinge, 2 the far end
    leaf = np.where(front & ~g.post, 1 - (1 - ax), 1 + (1 - g.z) / 2)
    beam = ~g.post & (front | (ax > 0.6))
    lap = (g.around - 0.25 + 0.5) % 1.0 - 0.5  # 0 in the middle of the front
    return {"hero": Hero("stab", 300, 2000), "score": Score(), "at": g, "flow": flow, "leaf": leaf, "beam": beam,
            "front": front, "ax": ax, "lap": lap, "top": g.y > 0.6, "lane": g.run % 3 / 3.0,
            "level": -0.55, "rise": -0.55, "surge": 0.0, "push": 0.0, "open": 0.0, "boat": -0.5, "row": -0.5,
            "fall": 9.0, "hold": 0.0, "pour": 0.0, "clap": 0.0, "flap": 0.0, "gleam": np.where(front, 1.0, 0.6)}


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    g, h = st["at"], st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    alive = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st.update(rise=-0.55, level=-0.55, fall=9.0)

    def ease(name, to, up, down=None):
        st[name] += (to - st[name]) * (1 - np.exp(-beats / (up if to > st[name] else down or up)))

    chorus = s.storm > 0.6
    scene = s.scene % 4 if chorus else 0
    ease("pour", float(chorus), 0.15, 1.5)
    ease("open", 1.0 if chorus else 0.0, 0.8, 2.0)
    pour = st["pour"]
    ease("hold", 0.0 if chorus else float(np.clip((8 - s.togo) / 6, 0, 1)), 0.5)
    hold = 1 - 0.65 * st["hold"]
    st["clap"] = 1.0 if ear.snap else st["clap"] * np.exp(-beats / 0.30)
    kick = ear.thump * (0.35 + 0.65 * s.drive)
    st["fall"] += beats
    if ear.beat:
        st["fall"] = 0.0
        st["push"] += 0.5
        st["row"] += 1 / 16
        st["flap"] = 1.0 - round(st["flap"])
        st["rise"] += 1 / 32
        if st["rise"] > 0.72:
            st["rise"] = -0.62  # the lock is full: let it out and take the next one up
    st["surge"] += (st["push"] - st["surge"]) * (1 - np.exp(-beats / 0.20))
    st["boat"] += (st["row"] - st["boat"]) * (1 - np.exp(-beats / 0.25))
    ease("level", st["rise"], 0.4, 0.9)

    # --- the lock, waiting ---
    lock = (1 - pour) * alive
    if lock > 0.02:
        level = st["level"] + 0.07 * kick
        depth = level - g.y
        wet = np.clip(depth * 12, 0, 1)
        glint = np.sin(9.0 * g.y + 5.0 * g.x - 4.0 * g.z + 2.2 * st["surge"] + 6.28 * st["lane"]) > 0.62 - 0.35 * ear.rumble
        rgb += c["water"] * (wet * glint * (0.35 + 0.35 * ear.rumble) * lock * hold)[:, None]
        # Each kick sends a wave down from the hull to the floor
        wave = np.clip(1.4 - np.abs(depth - 2.4 * st["fall"]) / 0.16, 0, 1) * (depth > 0)
        rgb += c["plum"] * (wave * np.exp(-st["fall"] / 0.9) * s.drive * lock * hold)[:, None]
        # The boat: hull on the water, cabin lights over it
        boat = g.post * st["gleam"]
        hull = boat * (np.abs(depth) < 0.17)
        cabin = boat * (np.abs(depth + 0.32) < 0.13)
        rgb *= (1 - 0.9 * hull)[:, None]
        rgb += c["plum"] * (hull * (0.65 + 0.45 * kick) * lock * hold)[:, None]
        rgb += c["cream"] * (cabin * (0.30 + 0.80 * h.level) * lock * s.hero_light)[:, None]
        # The shut gates across the top, with morning in the crack
        gate = st["front"] & st["top"] & ~g.post
        crack = 0.07 + 0.22 * (st["level"] + 0.7) + 0.10 * h.level
        rgb += c["gold"] * (gate * np.clip((crack - st["ax"]) * 16, 0, 1) * (0.55 + 0.45 * kick) * lock)[:, None]
        planks = gate * (st["ax"] > crack + 0.08) * (((st["ax"] * 5) % 1.0) < 0.68)
        rgb += c["plum"] * (planks * (0.15 + 0.85 * st["clap"] * s.drive) * lock * hold)[:, None]

    # --- morning ---
    if pour > 0.02:
        day = pour * alive
        flow = st["flow"]
        come = np.clip((2.6 * min(s.since, 9.0) - 0.2 - flow) * 3 + 1.2, 0, 1)  # the first light arrives
        wide = 0.27 + 0.14 * ear.rumble
        bars = (flow * 1.5 - st["surge"] + 0.12 * st["lane"]) % 1.0
        stream = np.clip((wide - bars) * 14, 0, 1) * np.clip(0.35 + bars / wide, 0, 1)
        power = 0.55 + 0.45 * kick
        if scene == 0:  # pouring
            rgb += c["gold"] * (stream * come * power * day)[:, None]
        elif scene == 1:  # three boats go by over a gold reflection
            rgb += c["dawn"] * (stream * (g.y < -0.6) * power * 0.9 * day)[:, None]
            by = (st["lap"] - st["boat"]) * 3 % 1.0
            hull = by < 0.42
            deck = np.abs(g.y - 0.05 * kick) < 0.62
            rgb += c["plum"] * (hull * ~deck * (g.y > 0) * (0.60 + 0.5 * kick) * day)[:, None]
            rgb += c["plum"] * (hull * g.post * deck * 0.75 * day)[:, None]
            lamps = hull * (by > 0.08) * (by < 0.36) * ((by * 12) % 1.0 < 0.55) * (g.y > 0)
            rgb *= (1 - 0.9 * lamps)[:, None]
            rgb += c["cream"] * (lamps * (0.35 + 0.75 * h.level) * day)[:, None]
        elif scene == 2:  # the lock fills with gold, eight beats to the brim, and out it goes
            fill = (st["surge"] * 2 / 8) % 1.0
            brim = -1.05 + 2.1 * min(1.0, fill / 0.88) if fill < 0.88 else 1.05 - 2.1 * (fill - 0.88) / 0.12
            under = np.clip((brim - g.y) * 12, 0, 1)
            rgb += c["gold"] * (under * stream * power * day)[:, None]
            rgb += c["plum"] * (np.clip(1.5 - np.abs(g.y - brim) / 0.13, 0, 1) * (0.7 + 0.4 * kick) * day)[:, None]
            rgb += c["water"] * ((1 - under) * (stream > 0.5) * g.post * 0.45 * day)[:, None]
        else:  # the gates keep time: shut across the front, open along the sides
            shut = st["flap"]
            at = 0.5 + 1.0 * (1 - shut)
            leaf = st["beam"] * (np.abs(st["leaf"] - at) < 0.46)
            rgb += c["gold"] * (leaf * (0.45 + 0.60 * kick) * day)[:, None]
            rgb += c["plum"] * (g.post * stream * st["gleam"] * power * day)[:, None]
        # The gates swinging open, once, from the middle to the hinge and away down the sides
        if s.since < 6:
            at = 2.0 * (1 - np.exp(-s.since / 1.0))
            edge = st["beam"] * np.clip(1.5 - np.abs(st["leaf"] - at) / 0.16, 0, 1)
            rgb += c["cream"] * (edge * np.clip(6 - s.since, 0, 1) * day)[:, None]
        # Claps knock on the front beam from both hinges
        knock = st["front"] & st["top"] & ~g.post
        rgb += c["cream"] * (knock * (st["ax"] > 0.75 - 0.45 * st["clap"]) * st["clap"] * 0.9 * day)[:, None]
        # Cabin light on the front posts for every stab
        berth = g.post & st["front"] & (np.abs(g.y - 0.30) < 0.10 + 0.16 * h.level)
        rgb *= (1 - 0.8 * day * h.level * berth)[:, None]
        rgb += c["cream"] * (berth * h.level * 0.95 * day)[:, None]
    rgb *= max(s.light, 0.25 * s.hero_light)
