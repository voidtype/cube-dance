"""A chain letter and a swindle. One cream envelope with a crimson wax seal opens on the front roof edge,
then two, four, and eight across the corners, each sending bright gold penny dots racing up the truss to the
sender at the front-top-right corner. The sender's hoard grows fat and hot as every lead note feeds it.

At the drop the wax seals shatter and the sender's light simply walks off with the lot: a blazing gold orb
marches round the front frame shedding coins while every envelope falls open, empty and hollow in cream and
ink. Across 8-bar acts the empty envelopes unfold into slicing paper flaps, cascade down the posts, and on the
second drop two rival hoards chase each other across the crowd's face."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "The Great Drum + Bass Swindle (Logistics Remix)",
    "artist": "London Elektricity",
    "bpm": 173.0,
    "seconds": 359,
}
SWATCHES = {
    "cream": "#e8c88c",
    "gold": "#ff9500",
    "wax": "#e81838",
    "ink": "#2a5ec4",
    "mint": "#fff2cc",
}
KNOBS = {
    "hoard": Knob(1.0, 0.3, 1.5),
    "envelopes": Knob(1.0, 0.3, 1.5),
}
PADS = {
    "penny": Pad("fire", "gold"),
    "bolt": Pad("hold", "wax"),
}
TAU = 2 * np.pi
# Front-first corner order (corner index bitmask: x=4, y=2, z=1 where + is 1)
# Corner 7=(+,+,+), 3=(-,+,+), 5=(+,-,+), 1=(-,-,+), 6=(+,+,-), 2=(-,+,-), 4=(+,-,-), 0=(-,-,-)
SENDER = 7
ORDER = (3, 5, 1, 7, 6, 2, 4, 0)
# Getaway path that spends most of its time on the crowd's front face (corners 7,3,1,5)
HEIST_PATH = (7, 3, 1, 5, 7, 6, 2, 3, 1, 5, 4, 5)


def paint(rgb, tone, much, where=None):
    """Add tone * much into rgb only where bright enough to matter."""
    lit = np.flatnonzero(much > 0.005)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = much[lit].astype(np.float32)[:, None]
        rgb[idx] += tone * w


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    cxyz = cube.corner_xyz.astype(np.float32)
    # Precompute distance from each corner (front-first order) for crisp envelopes
    envelopes = []
    for cid in ORDER:
        d = np.linalg.norm(xyz - cxyz[cid], axis=1).astype(np.float32)
        near = np.flatnonzero(d < 1.15)
        envelopes.append((cid, near, d[near]))
    # Shortest edge chains from each corner up to SENDER (corner 7)
    to_sender = {}
    for cid in range(8):
        path = [cid]
        cur = cid
        for bit in (1, 2, 4):  # bring z->+, then y->+, then x->+ (travels onto front face first!)
            if (cur & bit) == 0:
                cur ^= bit
                path.append(cur)
        if len(path) == 1:
            path = [7, 3, 7]
        to_sender[cid] = tuple(path)
    # Precompute front mask, roof rail, floor rail, posts
    front = (xyz[:, 2] > 0.5).astype(np.float32)
    roof = np.flatnonzero((xyz[:, 1] > 1.05) & (xyz[:, 2] > 0.5))
    floor = np.flatnonzero(xyz[:, 1] < -1.05)
    posts = np.flatnonzero(cube.posts)
    return {
        "hero": Hero("lead", 500, 1250),
        "score": Score(),
        "at": at,
        "xyz": xyz,
        "cxyz": cxyz,
        "envelopes": envelopes,
        "to_sender": to_sender,
        "front": front,
        "roof": roof,
        "floor": floor,
        "posts": posts,
        "post_y": ((xyz[posts, 1] + 1.3) / 2.6).astype(np.float32),
        "front_posts": (xyz[posts, 2] > 0.0).astype(np.float32),
        "pennies": [],  # [path_tuple, leg_idx, along, speed, age, is_coin_spill]
        "hoard_size": 0.35,
        "pot_flash": 0.0,
        "heist_pos": 0.0,
        "kick_wave": 9.0,
        "snare_flap": 0.0,
        "clock": 0.0,
        "swindle": 0.0,
        "note_flash": 0.0,
        "bass": 0.0,
        "burst": 9.0,
        "prev_drop": False,
        "penny_idx": 0,
    }


def spawn_penny(st, cid, speed=0.85, spill=False):
    path = st["to_sender"][cid]
    if spill:
        path = tuple(reversed(path))
    st["pennies"] = st["pennies"][-14:] + [[path, 0, 0.0, speed, 0.0, spill]]


def heist_xyz(cxyz, pos):
    """Interpolate a point walking smoothly along HEIST_PATH."""
    n = len(HEIST_PATH)
    p = pos % n
    i = int(p)
    frac = p - i
    a = cxyz[HEIST_PATH[i]]
    b = cxyz[HEIST_PATH[(i + 1) % n]]
    return a + (b - a) * np.float32(frac)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    if f.discontinuity:
        st["pennies"].clear()
        st.update(hoard_size=0.35, pot_flash=0.0, heist_pos=0.0, kick_wave=9.0,
                  snare_flap=0.0, swindle=0.0, note_flash=0.0, burst=9.0, bass=0.0)

    alive = min(1.0, 0.18 + 3.2 * f.energy)
    st["clock"] += beats * way
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))
    st["pot_flash"] *= np.exp(-beats / 0.65)
    st["snare_flap"] *= np.exp(-beats / 0.55)
    st["note_flash"] *= np.exp(-beats / 0.55)
    st["kick_wave"] += beats
    st["burst"] += beats

    hoard_k = f.knob["hoard"]
    env_k = f.knob["envelopes"]
    bolting = f.pad["bolt"].held

    # Determine whether we are in the swindle (post-drop high energy) or the chain-letter phase
    in_swindle = (s.drops > 0 and (s.storm > 0.42 or s.drive > 0.55) and s.calm < 6.0)
    # Tighten and hold down in the final 8 beats before a drop so the drop opens dramatically wider
    tighten = 0.0
    if s.togo < 8.0 and s.since > 4.0:
        tighten = float(np.clip(1.0 - s.togo / 8.0, 0.0, 1.0))

    if s.drop:
        st["burst"] = 0.0
        st["heist_pos"] = 0.25
        st["pot_flash"] = 1.0
        st["snare_flap"] = 1.0
        st["kick_wave"] = 0.0
        st["pennies"].clear()
        for cid in (3, 5, 1, 6):
            spawn_penny(st, cid, speed=1.35, spill=True)

    sw_goal = 1.0 if (in_swindle and tighten < 0.35) else 0.0
    st["swindle"] += (sw_goal - st["swindle"]) * (1.0 - np.exp(-beats / (0.35 if sw_goal > st["swindle"] else 2.0)))
    sw = st["swindle"]

    # Pad: penny fires 4 coins right across the front edges
    if f.pad["penny"].pressed:
        for cid in (3, 5, 1, 7):
            spawn_penny(st, cid, speed=1.25, spill=(sw > 0.5))
        st["pot_flash"] = max(st["pot_flash"], 0.9)

    # Rhythm triggers
    if ear.kick and (s.drive > 0.25 or sw > 0.3):
        st["kick_wave"] = 0.0
    if ear.snap and (s.drive > 0.25 or sw > 0.3):
        st["snare_flap"] = 1.0
        if sw > 0.5:
            st["penny_idx"] = (st["penny_idx"] + 1) % 4
            spawn_penny(st, ORDER[st["penny_idx"]], speed=1.4, spill=True)

    # Count how many envelopes exist in the chain-letter phase: 1 -> 2 -> 4 -> 8
    if s.drops == 0:
        if s.opened < 8:
            n_env = 1
        elif s.opened < 24:
            n_env = 2
        elif s.opened < 48:
            n_env = 4
        else:
            n_env = 8
    else:
        n_env = 4 if s.calm > 6.0 else 8

    # Hero lead notes: send pennies up to the sender before drop, or flare the fugitive hoard after drop
    if h.note:
        st["note_flash"] = 1.0
        st["pot_flash"] = 1.0
        if sw < 0.5:
            st["penny_idx"] = (st["penny_idx"] + 1) % max(1, min(n_env, 7))
            src = ORDER[st["penny_idx"]]
            if src == SENDER:
                src = 3
            spawn_penny(st, src, speed=0.95 + 0.35 * s.drive, spill=False)
            st["hoard_size"] = min(0.92, st["hoard_size"] + 0.045)
        else:
            st["penny_idx"] = (st["penny_idx"] + 1) % 4
            spawn_penny(st, ORDER[st["penny_idx"]], speed=1.3, spill=True)
    elif ear.beat and sw < 0.5 and s.drive > 0.3 and tighten < 0.5:
        st["penny_idx"] = (st["penny_idx"] + 1) % max(1, n_env)
        src = ORDER[st["penny_idx"]]
        if src == SENDER:
            src = 3
        spawn_penny(st, src, speed=0.75 + 0.35 * s.drive, spill=False)

    if sw < 0.5:
        # Slowly fatten the hoard with the chain
        target_hoard = (0.34 + 0.065 * n_env + 0.14 * s.drive) * (1.0 - 0.35 * tighten)
        st["hoard_size"] += (target_hoard - st["hoard_size"]) * (1.0 - np.exp(-beats / 8.0))
    else:
        # Walk off with the lot! Faster in double-speed or when bolt pad held
        pace = (0.58 + 0.36 * s.drive + 0.25 * st["bass"]) * (1.8 if bolting else 1.0)
        st["heist_pos"] = (st["heist_pos"] + beats * pace * way) % len(HEIST_PATH)

    xyz = st["xyz"]
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2
    front_bias = 0.55 + 0.45 * st["front"]

    # =========================================================================
    # 1. THE ENVELOPES (closed with wax seals before drop; open & empty after)
    # =========================================================================
    if sw < 0.98:
        chain_w = (1.0 - sw) * alive * 0.78 * (1.0 - 0.58 * tighten)
        # First envelope sits proudly on the front roof edge even at 0s
        roof_len = 0.52 + 0.44 * min(1.0, n_env / 2.0)
        rx = np.abs(xyz[st["roof"], 0])
        roof_mask = np.clip((roof_len * 1.15 - rx) * 10.0, 0.0, 1.0)
        paint(rgb, c["cream"], roof_mask * 0.46 * chain_w * env_k, st["roof"])
        for k in range(n_env):
            cid, near, d = st["envelopes"][k]
            if cid == SENDER:
                continue  # sender corner holds the gold hoard!
            # Crisp cream envelope pocket: outer band around corner, sealed with crimson wax
            outer = (0.54 + 0.08 * ear.thump * s.drive) * env_k * (1.0 - 0.34 * tighten)
            inner = 0.20 * env_k
            paper = np.clip((outer - d) * 18.0, 0.0, 1.0) * np.clip((d - inner) * 20.0, 0.0, 1.0)
            seal = np.clip((inner + 0.03 - d) * 24.0, 0.0, 1.0)
            is_front = 1.0 if (cid & 1) else 0.52
            pulse = 0.58 + 0.34 * ear.thump * s.drive
            paint(rgb, c["cream"], paper * pulse * chain_w * is_front * 0.76, near)
            paint(rgb, c["wax"], seal * (0.72 + 0.32 * st["snare_flap"]) * chain_w * is_front, near)

    # =========================================================================
    # 2. THE SWINDLE: EMPTY OPEN ENVELOPES & 4 ROTATING 8-BAR ACTS
    # =========================================================================
    if sw > 0.02:
        go = sw * alive * (0.85 + 0.20 * s.drive) * (1.0 - 0.52 * tighten)
        # Empty open envelopes at corners: crisp hollow cream-and-ink rims with dark empty centers
        # and wide open flaps that burst outward on kick/snare!
        flap_open = 0.14 * ear.thump + 0.16 * st["snare_flap"]
        for k, (cid, near, d) in enumerate(st["envelopes"]):
            is_front = 1.0 if (cid & 1) else 0.52
            rad = (0.66 + flap_open) * env_k
            hollow = (0.34 + 0.06 * st["snare_flap"]) * env_k
            if act == 2:
                shift = 0.14 * np.sin(st["clock"] * np.pi / 4.0 + k * 0.9)
                rad += shift
                hollow += shift * 0.7
            shell = np.clip((rad - d) * 18.0, 0.0, 1.0) * np.clip((d - hollow) * 20.0, 0.0, 1.0)
            ink_fold = np.clip((hollow + 0.09 - d) * 22.0, 0.0, 1.0) * np.clip((d - hollow + 0.06) * 22.0, 0.0, 1.0)
            paint(rgb, c["cream"], shell * 0.58 * go * is_front, near)
            paint(rgb, c["ink"], ink_fold * 0.98 * go * is_front, near)
            # Snare snaps torn crimson wax scraps on the front corners, or bolt pad seals them
            if (cid & 1) and (st["snare_flap"] > 0.15 or bolting):
                wax_w = max(st["snare_flap"] * 0.90, 0.95 if bolting else 0.0)
                seal = np.clip((0.23 - d) * 22.0, 0.0, 1.0)
                paint(rgb, c["wax"], seal * wax_w * go, near)

        # Act-specific big geometric movements so the 2-minute chorus keeps evolving every 8 bars
        if act == 0:
            # Flung-open empty envelope wings: crisp blue-ink & cream bars breathing along front posts & rails
            wing = np.clip(0.55 + 0.45 * np.cos(st["post_y"] * TAU - st["clock"] * np.pi * 0.5), 0.0, 1.0)
            post_bar = np.clip((wing - 0.52) * 5.0, 0.0, 1.0) * (0.45 + 0.55 * st["front_posts"])
            paint(rgb, c["ink"], post_bar * (0.65 + 0.35 * ear.thump) * go, st["posts"])
            # Front roof flap swung wide in parchment cream on beats
            rx = np.abs(xyz[st["roof"], 0])
            roof_open = np.clip((rx - 0.25) * 8.0, 0.0, 1.0)
            paint(rgb, c["cream"], roof_open * (0.55 + 0.45 * st["snare_flap"]) * go * env_k, st["roof"])
        elif act == 1:
            # Giant unfolded paper envelope flaps slicing through the cube on the beat
            ang = st["clock"] * np.pi / 8.0
            flap1 = inside(slab(turned(xyz, ang, 0.65 + 0.25 * ear.thump, 0.2), 0.14 * env_k))
            flap2 = inside(slab(turned(xyz, -ang + 1.2, -0.55, 0.4), 0.13 * env_k))
            paint(rgb, c["cream"], flap1 * 0.55 * go * front_bias)
            paint(rgb, c["ink"], flap2 * (1.0 - flap1) * 0.85 * go)
            paint(rgb, c["gold"], flap1 * flap2 * 0.98 * go)
        elif act == 2:
            # Stolen coin ring orbiting horizontally around the waist + paper bars falling down posts
            y_band = np.abs(xyz[:, 1] - 0.35 * np.sin(st["clock"] * np.pi / 8.0))
            ring = np.clip((0.20 - y_band) * 18.0, 0.0, 1.0)
            coins = (np.sin(st["at"].around * TAU * 8.0 - st["clock"] * np.pi * 1.5) > 0.28).astype(np.float32)
            paint(rgb, c["gold"], ring * coins * 0.92 * go * front_bias)
            fall = (st["post_y"] + st["clock"] * 0.35) % 1.0
            bar = np.clip((0.18 - np.abs(fall - 0.5)) * 16.0, 0.0, 1.0)
            paint(rgb, c["cream"], bar * 0.55 * go * (0.35 + 0.65 * st["front_posts"]), st["posts"])
        elif act == 3 or second:
            # Rival heist: a bold vertical crimson wax slash sweeping the front face on beats
            sweep = np.sin(st["clock"] * np.pi / 4.0) * 1.15
            sheet = np.clip((0.22 - np.abs(xyz[:, 0] - sweep)) * 16.0, 0.0, 1.0) * (xyz[:, 2] > 0.2)
            paint(rgb, c["wax"], sheet * 0.78 * go * (0.65 + 0.35 * ear.thump))

        # Bass undertow: heavy bag of gold dragging along the front floor rail
        if st["bass"] > 0.08:
            fx = xyz[st["floor"], 0]
            fz = xyz[st["floor"], 2]
            drag = np.clip(0.25 + 0.75 * np.sin(fx * 2.6 - st["clock"] * np.pi * 0.5), 0.0, 1.0)
            f_front = np.where(fz > 0.2, 1.0, 0.32).astype(np.float32)
            paint(rgb, c["gold"], (0.32 + 0.68 * drag) * st["bass"] * 0.92 * go * f_front, st["floor"])

    # =========================================================================
    # 3. THE DROP BURST: WAX SHATTERS & GOLD HEIST ERUPTS FROM CORNER 7
    # =========================================================================
    if st["burst"] < 2.6:
        b = st["burst"]
        dist7 = np.linalg.norm(xyz - st["cxyz"][SENDER], axis=1).astype(np.float32)
        wave_r = 0.40 + 1.55 * b
        ring = np.clip((0.28 - np.abs(dist7 - wave_r)) * 12.0, 0.0, 1.0) * max(0.0, 1.0 - b / 2.6)
        paint(rgb, c["gold"], ring * 0.95 * alive)
        paint(rgb, c["mint"], np.clip((0.10 - np.abs(dist7 - wave_r)) * 20.0, 0.0, 1.0) * max(0.0, 1.0 - b / 1.8) * 0.75 * alive)

    # Fade background cleanly before a drop (s.light)
    rgb *= s.light

    # =========================================================================
    # 4. HERO LAYER: SENDER'S HOARD (stationary before drop; walks off after!)
    #    + GOLD PENNY DOTS travelling along edges
    # =========================================================================
    hero_w = s.hero_light * alive * hoard_k
    if sw < 0.5:
        # Stationary swollen sender at front-top-right corner 7
        pos_a = st["cxyz"][SENDER]
        r_hoard = (st["hoard_size"] + 0.12 * st["pot_flash"] + 0.08 * st["bass"]) * hoard_k
        d_hoard = np.linalg.norm(xyz - pos_a, axis=1).astype(np.float32)
        near = np.flatnonzero(d_hoard < r_hoard + 0.12)
        body = np.clip((r_hoard - d_hoard[near]) * 14.0, 0.0, 1.0)
        core = np.clip((r_hoard * 0.36 - d_hoard[near]) * 18.0, 0.0, 1.0)
        bright = (0.80 + 0.30 * st["pot_flash"] + 0.20 * h.level) * hero_w
        paint(rgb, c["gold"], body * bright, near)
        paint(rgb, c["mint"], core * (0.45 + 0.45 * st["note_flash"]) * hero_w, near)
    else:
        # Fugitive Sender Hoard walking off along HEIST_PATH (saturated amber-gold beacon + wake!)
        pos_a = heist_xyz(st["cxyz"], st["heist_pos"])
        r_orb = (0.72 + 0.16 * st["note_flash"] + 0.16 * ear.thump + 0.12 * st["bass"]) * hoard_k
        d_a = np.linalg.norm(xyz - pos_a, axis=1).astype(np.float32)
        near_a = np.flatnonzero(d_a < r_orb + 0.12)
        body_a = np.clip((r_orb - d_a[near_a]) * 14.0, 0.0, 1.0)
        core_a = np.clip((r_orb * 0.36 - d_a[near_a]) * 18.0, 0.0, 1.0)
        # Carve out background slightly where the hoard sits so its rich gold never washes to white
        rgb[near_a] *= (1.0 - 0.65 * body_a)[:, None]
        paint(rgb, c["gold"], body_a * (1.08 + 0.28 * st["note_flash"]) * hero_w, near_a)
        paint(rgb, c["mint"], core_a * (0.60 + 0.45 * h.level + 0.35 * st["note_flash"]) * hero_w, near_a)

        # Trailing gold wake right behind the fugitive hoard so its direction is unmistakable
        pos_t = heist_xyz(st["cxyz"], st["heist_pos"] - 0.42 * way)
        d_t = np.linalg.norm(xyz - pos_t, axis=1).astype(np.float32)
        near_t = np.flatnonzero(d_t < 0.55 * hoard_k)
        wake = np.clip((0.52 * hoard_k - d_t[near_t]) * 12.0, 0.0, 1.0)
        paint(rgb, c["gold"], wake * 0.68 * hero_w, near_t)

        # Kick shockwave expanding from the walking hoard
        if st["kick_wave"] < 1.1 and s.drive > 0.3:
            kw_r = 0.52 + 1.85 * st["kick_wave"]
            kw = np.clip((0.18 - np.abs(d_a - kw_r)) * 16.0, 0.0, 1.0) * (1.0 - st["kick_wave"] / 1.1)
            paint(rgb, c["gold"], kw * 0.90 * hero_w * front_bias)

        # On second drop (or act 3), a second rival fugitive walks opposite on the front!
        if second or act == 3:
            pos_b = heist_xyz(st["cxyz"], st["heist_pos"] + len(HEIST_PATH) * 0.5)
            d_b = np.linalg.norm(xyz - pos_b, axis=1).astype(np.float32)
            r_b = (0.50 + 0.12 * ear.thump) * hoard_k
            near_b = np.flatnonzero(d_b < r_b + 0.12)
            body_b = np.clip((r_b - d_b[near_b]) * 14.0, 0.0, 1.0)
            core_b = np.clip((r_b * 0.32 - d_b[near_b]) * 18.0, 0.0, 1.0)
            rgb[near_b] *= (1.0 - 0.65 * body_b)[:, None]
            paint(rgb, c["wax"], body_b * 0.92 * hero_w, near_b)
            paint(rgb, c["mint"], core_b * (0.45 + 0.40 * st["note_flash"]) * hero_w, near_b)

    # Travelling gold penny dots along exact cube edges
    alive_pennies = []
    for p_item in st["pennies"]:
        path, leg, along, speed, age, spill = p_item
        age += beats
        along += beats * speed * (1.6 if bolting else 1.0)
        while along >= 1.0 and leg < len(path) - 2:
            along -= 1.0
            leg += 1
        if along >= 1.0:
            # Arrived at sender! Pulse the pot!
            if not spill:
                st["pot_flash"] = min(1.0, st["pot_flash"] + 0.45)
            continue
        if age > 8.0:
            continue
        p_item[1], p_item[2], p_item[4] = leg, along, age
        alive_pennies.append(p_item)
        spot, prog = f.cube.route(path[leg], path[leg + 1])
        gap = prog - along
        head = np.clip((0.085 - np.abs(gap)) * 36.0, 0.0, 1.0)
        tail = np.clip(1.0 + gap / 0.28, 0.0, 1.0) * (gap < -0.05) * 0.45
        tone = c["mint"] if spill else c["gold"]
        paint(rgb, tone, (head + tail) * (1.15 if head.any() else 0.7) * hero_w, spot)
    st["pennies"] = alive_pennies

    # Pad lights
    f.light("penny", c["gold"], 0.3 + 0.7 * st["pot_flash"])
    f.light("bolt", c["wax"], 0.3 + 0.7 * (1.0 if bolting else sw))
