"""A lucky cat in a shop window: plump porcelain-cream curves frame the lower front corners with
pointed cream ears up top, a crisp lacquer-red collar band across the front posts, one gleaming
gold bell swinging at the centre of the sill, and a single right paw tipping gracefully down and
up on the offbeat, never in a hurry. Every beckon draws a warm customer dot forward from the
street along the side rails toward the window.

At the drop the other paw wakes up and beckons too, while round gold coins roll in along both
sides of the cube on every kick and pile up into a rising, bass-pulsing golden hoard along the
floor until she is sitting on them. Later scenes alternate left and right paws in 8-beat blocks,
tumble coins down the side frames, and open the second drop with twin golden coin streams.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "So Good", "artist": "NOSI", "bpm": 125.0, "seconds": 219}
SWATCHES = {
    "cream": "#fff2d4",
    "collar": "#ff1420",
    "gold": "#ffbe00",
    "lantern": "#ff6a08",
}
KNOBS = {
    "coins": Knob(1.0, 0.3, 1.8),
    "beckon": Knob(1.0, 0.4, 2.0),
}
PADS = {
    "coin": Pad("fire", "gold"),
    "shop": Pad("hold", "collar"),
}


def paint(rgb, idx, tone, weight):
    """Add weighted RGB to indexed LEDs."""
    lit = np.flatnonzero(weight > 0.015)
    if lit.size:
        rgb[idx[lit]] += weight[lit].astype(np.float32)[:, None] * tone


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Front shop-window geometry (z > 0.65)
    front_right_post = np.flatnonzero(at.post & (z > 0.65) & (x > 0.65))
    front_left_post = np.flatnonzero(at.post & (z > 0.65) & (x < -0.65))
    front_posts = np.flatnonzero(at.post & (z > 0.65))
    all_posts = np.flatnonzero(at.post)

    # Plump porcelain-cream cat body: lower-front curved haunches (front bottom rail ends + lower front posts)
    # Leave a clean dark pocket right at the centre of the sill (|x| < 0.24) so the one gold bell gleams!
    body_d = np.sqrt(np.square(x / 1.18) + np.square((y + 0.58) / 0.52) + np.square((z - 1.0) / 0.38)).astype(np.float32)
    body_idx = np.flatnonzero((body_d < 1.12) & (y < -0.18) & (z > 0.72))
    bx_body, by_body = x[body_idx], y[body_idx]
    bell_pocket = np.where((by_body < -0.84) & (np.abs(bx_body) < 0.28), np.clip((np.abs(bx_body) - 0.14) * 7.0, 0.0, 1.0), 1.0)
    body_w = (np.clip((1.06 - body_d[body_idx]) * 5.0, 0.0, 1.0) * bell_pocket).astype(np.float32)

    # Pointed cat ears at top-left front corner (3) and top-right front corner (7)
    ear_l_d = np.linalg.norm(cube.xyz - cube.corner_xyz[3], axis=1).astype(np.float32)
    ear_r_d = np.linalg.norm(cube.xyz - cube.corner_xyz[7], axis=1).astype(np.float32)
    ear_l_idx = np.flatnonzero(ear_l_d < 0.52)
    ear_r_idx = np.flatnonzero(ear_r_d < 0.52)
    ear_l_w = np.clip((0.46 - ear_l_d[ear_l_idx]) * 4.0, 0.0, 1.0).astype(np.float32)
    ear_r_w = np.clip((0.46 - ear_r_d[ear_r_idx]) * 4.0, 0.0, 1.0).astype(np.float32)
    # Inner red ear accents on the diagonal cross-bars of corners 3 and 7
    ear_in_idx = np.flatnonzero(cube.diagonals & (y > 0.65) & (z > 0.65))

    # Crisp red collar line across the front posts at neck height (y ≈ -0.14) and wrapping lightly to side posts
    collar_front = np.flatnonzero(at.post & (z > 0.65) & (np.abs(y + 0.14) < 0.14))
    collar_front_w = np.clip((0.13 - np.abs(y[collar_front] + 0.14)) * 18.0, 0.0, 1.0).astype(np.float32)
    collar_back = np.flatnonzero(at.post & (z < -0.65) & (np.abs(y + 0.14) < 0.12))
    collar_back_w = np.clip((0.11 - np.abs(y[collar_back] + 0.14)) * 18.0, 0.0, 1.0).astype(np.float32)

    # Gold bell at the center of the front window sill (bottom front rail, x ≈ 0)
    bot_front = np.flatnonzero((y < -0.84) & (z > 0.84))
    bf_x = x[bot_front]

    # Top front awning rail (for subtle coin-sparkle & clap glints)
    top_front = np.flatnonzero((y > 0.84) & (z > 0.84))
    tf_x = x[top_front]

    # Left & right side street rails (bottom side edges: corner 0->1 on left, corner 4->5 on right!)
    # Customer dots walk IN along these from the street (z=-1 -> z=+1), and round gold coins roll IN along both sides!
    street_l_idx, street_l_t = cube.route(0, 1)  # 0 at back (-z), 1 at front (+z)
    street_r_idx, street_r_t = cube.route(4, 5)
    # Upper side rails for Scene 2 overflowing coins (2->3 and 6->7)
    upper_l_idx, upper_l_t = cube.route(2, 3)
    upper_r_idx, upper_r_t = cube.route(6, 7)

    # Coin hoard zone: bottom rails + lower portion of posts where gold coins pile up until she's sitting on them!
    hoard_idx = np.flatnonzero((y < -0.16) & ((z > -0.75) | (y < -0.84)))
    h_y01 = np.clip((y[hoard_idx] + 1.0) / 0.84, 0.0, 1.0).astype(np.float32)  # 0 at floor, 1 at collar height
    h_front = np.where(z[hoard_idx] > 0.55, 1.0, np.where(z[hoard_idx] > -0.55, 0.72, 0.25)).astype(np.float32)
    # Round coin texture (stacked round coin glints so the hoard reads as piled coins, not a flat wash!)
    h_coin_tex = (0.55 + 0.45 * np.sin(x[hoard_idx] * 14.0 + z[hoard_idx] * 14.0 + y[hoard_idx] * 22.0)).astype(np.float32)

    return {
        "hero": Hero("voice", 260, 1050),
        "score": Score(),
        "grain_h": at.grain[hoard_idx],
        "frp_idx": front_right_post,
        "frp_y": y[front_right_post],
        "flp_idx": front_left_post,
        "flp_y": y[front_left_post],
        "body_idx": body_idx,
        "body_w": body_w,
        "ear_l": (ear_l_idx, ear_l_w),
        "ear_r": (ear_r_idx, ear_r_w),
        "ear_in": ear_in_idx,
        "collar_f": (collar_front, collar_front_w),
        "collar_b": (collar_back, collar_back_w),
        "bot_front": bot_front,
        "bf_x": bf_x,
        "top_front": top_front,
        "tf_x": tf_x,
        "streets": ((street_l_idx, street_l_t), (street_r_idx, street_r_t)),
        "uppers": ((upper_l_idx, upper_l_t), (upper_r_idx, upper_r_t)),
        "hoard_idx": hoard_idx,
        "h_y01": h_y01,
        "h_front": h_front,
        "h_coin_tex": h_coin_tex,
        # State
        "clock": 0.0,
        "paw_phase": 0.0,
        "customers": [],   # [side 0/1, t 0..1.15, age]
        "coins": [],       # [side 0/1, t 0..1.05, upper_bool, size]
        "hoard": 0.0,      # 0..1 how high the gold coin pile has risen under her!
        "kick": 9.0,
        "snap": 9.0,
        "bass": 0.0,
        "flare": 0.0,
        "bell_ring": 0.0,
        "beat_n": 0,
        "last_beckon": -1,
        "coin_boost": 0.0,
    }


def _spawn_customer(st, side):
    st["customers"] = st["customers"][-5:] + [[int(side), 0.0, 0.0]]


def _spawn_coin(st, side, upper=False, size=0.11):
    st["coins"] = st["coins"][-10:] + [[int(side), 0.0, bool(upper), float(size)]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st["customers"].clear()
        st["coins"].clear()
        st.update(clock=0.0, paw_phase=0.0, hoard=0.0, kick=9.0, snap=9.0,
                  bass=0.0, flare=0.0, bell_ring=0.0, beat_n=0, last_beckon=-1, coin_boost=0.0)

    alive = min(1.0, 3.0 * f.energy + 0.12)
    coin_k = float(f.knob["coins"])
    beckon_k = float(f.knob["beckon"])
    shop_hold = f.pad["shop"].held

    st["clock"] += beats * way
    st["coin_boost"] *= np.exp(-beats / 3.0)
    if ear.beat:
        st["beat_n"] += 1
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    if h.note:
        st["flare"] = 1.0
        st["bell_ring"] = 1.0
    st["flare"] *= np.exp(-beats / 0.55)
    st["bell_ring"] *= np.exp(-beats / 0.85)

    # Stay cleanly in drop mode across the full Chorus sections
    in_chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    raging = ((s.drops > 0 and (s.storm > 0.42 or in_chorus)) or st["coin_boost"] > 0.15) and not shop_hold
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4 if raging else -1
    block8 = (st["beat_n"] // 8) % 2

    # Hold down tightly right before a drop so the second paw + rolling gold coins explode open!
    building = (not raging) and (s.togo < 10) and (s.since > 6)
    hold_down = 1.0
    if building:
        hold_down = 0.30 + 0.70 * np.clip((s.togo - 1.5) / 8.5, 0.0, 1.0)

    cream, collar, gold, lantern = c["cream"], c["collar"], c["gold"], c["lantern"]

    if s.drop and not shop_hold:
        st["hoard"] = max(st["hoard"], 0.38 if not second else 0.58)
        st["bell_ring"] = 1.0
        # Instant pair of shining round gold coins rolling in from both sides on beat 1!
        _spawn_coin(st, 0, False, 0.13)
        _spawn_coin(st, 1, False, 0.13)
        if second:
            _spawn_coin(st, 0, True, 0.11)
            _spawn_coin(st, 1, True, 0.11)
    if f.pad["coin"].pressed:
        st["coin_boost"] = 1.0
        st["bell_ring"] = 1.0
        st["hoard"] = min(1.0, st["hoard"] + 0.25)
        _spawn_coin(st, 0, False, 0.13)
        _spawn_coin(st, 1, False, 0.13)

    # --- 1. THE PLUMP CREAM LUCKY CAT & EARS (always facing the crowd in the front window!) ---
    # Plump warm porcelain body curves along lower front frame
    body_lvl = (0.30 + 0.16 * ear.thump * s.drive + (0.22 if raging else 0.0)) * alive * hold_down
    paint(rgb, st["body_idx"], cream, st["body_w"] * body_lvl)

    # Pointed porcelain cat ears at top-left (3) and top-right (7) corners
    ear_lvl = (0.34 + 0.22 * st["flare"] + (0.20 if raging else 0.0)) * alive * hold_down
    for e_idx, e_w in (st["ear_l"], st["ear_r"]):
        paint(rgb, e_idx, cream, e_w * ear_lvl)
    # Tiny red inner ear tips on the front top corner cross-bars
    paint(rgb, st["ear_in"], collar * 0.85,
          np.full(st["ear_in"].size, (0.30 + 0.30 * ear.thump * s.drive) * alive * hold_down, np.float32))

    # --- 2. THE RED COLLAR LINE ---------------------------------------------------------------
    snap_e = np.exp(-st["snap"] / 0.26)
    col_lvl = (0.58 + 0.35 * st["bass"] + (0.45 * snap_e if raging else 0.20 * snap_e * s.drive)) * alive * hold_down
    cf_idx, cf_w = st["collar_f"]
    paint(rgb, cf_idx, collar, cf_w * col_lvl)
    if raging:
        # In the drop the red collar wraps warmly round the back posts on claps
        cb_idx, cb_w = st["collar_b"]
        paint(rgb, cb_idx, collar, cb_w * (0.25 + 0.65 * snap_e) * alive)

    # --- 3. CUSTOMER DOTS DRAWN IN FROM THE STREET (outside the drop) -------------------------
    # Unhurried offbeat beckon cycle: 1 beckon every 2 beats (never in a hurry!)
    st["paw_phase"] += beats * (0.50 if not raging else (0.55 if act != 2 else 0.78)) * min(1.5, max(0.5, beckon_k))
    beckon_id = int(np.floor(st["paw_phase"] + 0.25))  # ticks on the offbeat dip!
    if beckon_id != st["last_beckon"]:
        st["last_beckon"] = beckon_id
        if not raging and not building:
            _spawn_customer(st, beckon_id % 2)

    for cust in st["customers"]:
        cust[1] += beats * 0.28
        cust[2] += beats
    st["customers"] = [cust for cust in st["customers"] if cust[1] < 1.12]
    for side, t_pos, age in st["customers"]:
        s_idx, s_t = st["streets"][side]
        # Warm glowing customer dot strolling in from the dark street toward the shop window
        dot = np.clip((0.068 - np.abs(s_t - min(1.0, t_pos))) * 34.0, 0.0, 1.0)
        fade = np.clip((1.12 - t_pos) * 5.0, 0.0, 1.0)
        paint(rgb, s_idx, lantern * 0.65 + gold * 0.35, dot * fade * 1.15 * alive * hold_down)

    # --- 4. THE DROP: ROLLING ROUND GOLD COINS & RISING GOLDEN HOARD --------------------------
    if raging:
        # Spawn rolling round gold coins along both sides on every kick!
        if ear.kick:
            if act == 1:
                _spawn_coin(st, st["beat_n"] % 2, False, 0.12)
            elif act == 2:
                _spawn_coin(st, 0, False, 0.11)
                _spawn_coin(st, 1, False, 0.11)
                if st["beat_n"] % 2 == 0:
                    _spawn_coin(st, block8, True, 0.10)
            else:
                _spawn_coin(st, 0, False, 0.12)
                _spawn_coin(st, 1, False, 0.12)
        # Build the coin pile up steadily until she is sitting on a gleaming mound of gold!
        st["hoard"] = min(1.0, st["hoard"] + beats * 0.045 + (0.045 if ear.kick else 0.0))
    else:
        # Coins gently clear back out during calm breakdowns
        st["hoard"] = max(0.0, st["hoard"] - beats * 0.08)

    # Advance rolling coins along left & right sides; each arrival adds a sparkle to the hoard
    coin_speed = (0.48 if act != 3 else 0.62) * way
    for cn in st["coins"]:
        cn[1] += beats * coin_speed
    st["coins"] = [cn for cn in st["coins"] if 0.0 <= cn[1] <= 1.08]
    for side, t_pos, is_upper, sz in st["coins"]:
        c_idx, c_t = st["uppers"][side] if is_upper else st["streets"][side]
        # Crisp round gold coin disc rolling forward along the side rails!
        r_coin = sz * (0.75 + 0.35 * coin_k)
        dist = np.abs(c_t - t_pos)
        disc = np.clip((r_coin - dist) * 28.0, 0.0, 1.0)
        rim = np.clip((0.024 - np.abs(dist - r_coin * 0.80)) * 50.0, 0.0, 1.0)
        rgb[c_idx] *= 1.0 - 0.65 * disc[:, None]
        paint(rgb, c_idx, gold * 0.90 + lantern * 0.10, disc * 1.25 * alive)
        paint(rgb, c_idx, cream, rim * 0.70 * alive)

    # Render the rising golden coin hoard she sits on (replaces cream on lower sill with rich saturated gold!)
    if st["hoard"] > 0.03:
        pile_h = (0.16 + 0.72 * st["hoard"]) * min(1.25, coin_k)
        in_pile = np.clip((pile_h - st["h_y01"]) * 12.0, 0.0, 1.0)
        # Displace underlying cream so the piled coins shine in unmistakable rich coin-gold!
        rgb[st["hoard_idx"]] *= 1.0 - 0.80 * (in_pile * st["h_front"])[:, None]
        # Sub-bass (0.73!) & kick make the piled coins throb and gleam richly
        bass_throb = 0.55 + 0.55 * st["bass"] + 0.35 * np.exp(-st["kick"] / 0.32)
        hoard_w = in_pile * st["h_coin_tex"] * st["h_front"] * bass_throb * alive
        top_rim = np.clip((0.12 - np.abs(st["h_y01"] - pile_h)) * 14.0, 0.0, 1.0) * st["h_front"]
        paint(rgb, st["hoard_idx"], gold * 0.85 + lantern * 0.15, hoard_w * 0.95)
        paint(rgb, st["hoard_idx"], gold, top_rim * (0.75 + 0.40 * st["bass"]) * alive)

        # Hi-hats: crisp gold coin glints twinkling across the hoard
        if ear.air > 0.22:
            glint = ((st["grain_h"] + 0.27 * int(st["clock"] * 4)) % 1.0) < (0.075 * ear.air)
            if glint.any():
                paint(rgb, st["hoard_idx"], cream, (glint * in_pile * st["h_front"]).astype(np.float32) * 0.85 * alive)

    # Top front awning: subtle gold shimmer on claps during drops so the shop window feels festive
    if raging and snap_e > 0.05:
        awning = np.clip(0.85 - 0.55 * np.abs(st["tf_x"]), 0.0, 1.0)
        paint(rgb, st["top_front"], gold * 0.7 + cream * 0.3, awning * snap_e * 0.65 * alive)

    # Fade world to black before a drop (hero paw & gold bell stay visible longest!)
    rgb *= s.light

    # --- 5. HERO: THE BECKONING PAW(S) & ONE GOLD BELL (always clearest on the front!) --------
    hero_gain = s.hero_light * alive

    # One gleaming gold bell swinging gently at the centre of the front window sill
    bell_sway = 0.14 * np.sin(st["clock"] * 1.5) * (1.0 + 0.6 * st["bell_ring"])
    bell_d = np.abs(st["bf_x"] - bell_sway)
    bell_core = np.clip((0.16 + 0.05 * st["bell_ring"] - bell_d) * 24.0, 0.0, 1.0)
    bell_shine = np.clip((0.055 - bell_d) * 45.0, 0.0, 1.0)
    rgb[st["bot_front"]] *= 1.0 - 0.78 * bell_core[:, None]
    paint(rgb, st["bot_front"], gold * 0.90 + lantern * 0.10, bell_core * (1.05 + 0.40 * st["bell_ring"]) * hero_gain)
    paint(rgb, st["bot_front"], cream, bell_shine * (0.45 + 0.75 * st["bell_ring"]) * hero_gain)

    # Paw beckoning motion: tips smoothly DOWN toward the collar on the offbeat, then back UP!
    amp = 0.36 * min(1.30, max(0.55, beckon_k))
    right_dip = 0.5 - 0.5 * np.cos(2.0 * np.pi * st["paw_phase"])  # dips down at phase = 0.5 (offbeat!)
    if act == 1:
        left_dip = 0.5 - 0.5 * np.cos(2.0 * np.pi * (st["paw_phase"] + 0.5))
    elif act == 3:
        left_dip = 0.5 - 0.5 * np.cos(2.0 * np.pi * (st["paw_phase"] + 0.25))
    else:
        left_dip = right_dip

    def draw_paw(p_idx, p_y, dip, power=1.0):
        # Plump cream paw pad moving smoothly between y=+0.82 (up) and y=+0.10 (tipped down on offbeat)
        tip_y = 0.82 - (2.0 * amp) * dip
        dist = np.abs(p_y - tip_y)
        pad_core = np.clip((0.18 + 0.04 * st["flare"] - dist) * 18.0, 0.0, 1.0)
        arm = np.clip((tip_y - p_y) * 10.0, 0.0, 1.0) * np.clip((p_y - 0.02) * 10.0, 0.0, 1.0) * 0.45
        paw_w = np.maximum(pad_core, arm) * power * (0.90 + 0.45 * max(st["flare"], 0.6 * h.level)) * hero_gain
        rgb[p_idx] *= 1.0 - 0.60 * np.clip(pad_core * power, 0.0, 1.0)[:, None]
        paint(rgb, p_idx, cream, paw_w)
        if st["flare"] > 0.08:
            paint(rgb, p_idx, gold, pad_core * st["flare"] * 0.45 * power * hero_gain)

    # Right paw ALWAYS beckons (unhurried single paw in shop window!)
    draw_paw(st["frp_idx"], st["frp_y"], right_dip, 1.0)

    # Left paw wakes up at the DROP!
    if raging:
        draw_paw(st["flp_idx"], st["flp_y"], left_dip, 1.0)

    f.light("coin", gold, 0.30 + 0.70 * max(st["hoard"], st["bell_ring"]))
    f.light("shop", collar, 0.25 + 0.75 * (1.0 if shop_hold or not raging else 0.25))
