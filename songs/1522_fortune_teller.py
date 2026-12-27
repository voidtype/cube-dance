"""A playground fortune teller: four folded paper beaks in the top corners, coral outside and cream inside,
pinching open one way then the other to count out the beats. Every vocal note peeks under a front flap
to glimpse a hidden rose secret; kicks shoot crisp creases down the front posts, snares shear a cream
fold across the front bottom rail, and bass pulses a rose heart in the open seam. Before a drop the beaks
fold tight to count down the pick. At the drop a front flap lifts all the way back, unfolding wide to
reveal the exact same radiant rose glow hiding under every flap. Later scenes alternate lifted diagonal
flaps and unfold the paper into crisp origami creases; later drops throw both front flaps open together."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Your Love - Culture Shock Remix",
    "artist": "Moko, Culture Shock",
    "bpm": 174.0,
    "seconds": 295,
}
SWATCHES = {
    "coral": "#ff4a2e",
    "cream": "#ffebd0",
    "rose": "#ff0a6c",
    "blush": "#ff88bc",
}
KNOBS = {
    "fold": Knob(1.0, 0.3, 1.8),
    "secret": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "peek": Pad("fire", "rose"),
    "pinch": Pad("toggle", "coral"),
}

TOP_CORNERS = (
    (1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
    (1.0, 1.0, -1.0),
    (-1.0, 1.0, -1.0),
)


def paint(rgb, tone, much, where=None):
    """Add a single colour where brightness is non-trivial."""
    lit = np.flatnonzero(much > 0.015)
    if lit.size:
        m = much[lit].astype(np.float32)[:, None]
        if where is None:
            rgb[lit] += tone * m
        else:
            rgb[where[lit]] += tone * m


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), axis=1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    top_d = np.stack(
        [np.linalg.norm(p - np.array(c, np.float32), axis=1) for c in TOP_CORNERS],
        axis=0,
    ).astype(np.float32)
    quad = ((x < 0).astype(int) + 2 * (z < 0).astype(int))  # 0:FR, 1:FL, 2:BR, 3:BL
    d_near = top_d[quad, np.arange(cube.n)]
    # Only LEDs in the upper zone near top corners belong to the four beaks
    beak_idx = np.flatnonzero(d_near < 0.96)
    beak_d = d_near[beak_idx]
    beak_q = quad[beak_idx]
    beak_x = np.abs(x[beak_idx])
    beak_y = y[beak_idx]
    beak_z = z[beak_idx]
    beak_outer = (
        ((beak_x > 0.94).astype(int) + (np.abs(beak_y) > 0.94).astype(int) + (np.abs(beak_z) > 0.94).astype(int))
        >= 2
    )
    beak_is_x = (beak_y > 0.78) & (np.abs(beak_z) > 0.78)  # horizontal top X-rails
    beak_is_z = (beak_y > 0.78) & (beak_x > 0.78)          # horizontal top Z-rails
    beak_is_post = at.post[beak_idx]

    front = np.flatnonzero(z > 0.75)
    front_posts = np.flatnonzero(at.post & (z > 0.75))
    all_posts = np.flatnonzero(at.post)
    front_top = np.flatnonzero(cube.rails & (y > 0.75) & (z > 0.75))
    front_bot = np.flatnonzero(cube.rails & (y < -0.75) & (z > 0.75))
    bot_rails = np.flatnonzero(cube.rails & (y < -0.75))
    top_rails = np.flatnonzero(cube.rails & (y > 0.75))

    face_u = np.where(np.abs(z) >= np.abs(x), x, z).astype(np.float32)
    diamond = (np.abs(face_u) + np.abs(y)).astype(np.float32)
    origami_idx = np.flatnonzero((z > 0.65) | (np.abs(x) > 0.75))

    return {
        "hero": Hero("voice", 320, 1250),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "top_d": top_d,
        "beak_idx": beak_idx,
        "beak_d": beak_d,
        "beak_q": beak_q,
        "beak_x": beak_x,
        "beak_y": beak_y,
        "beak_z": beak_z,
        "beak_outer": beak_outer,
        "beak_is_x": beak_is_x,
        "beak_is_z": beak_is_z,
        "beak_is_post": beak_is_post,
        "front": front,
        "front_posts": front_posts,
        "all_posts": all_posts,
        "front_top": front_top,
        "front_bot": front_bot,
        "bot_rails": bot_rails,
        "top_rails": top_rails,
        "face_u": face_u,
        "diamond": diamond,
        "origami_idx": origami_idx,
        "clock": 0.0,
        "count": 0,
        "way": 0,
        "jaw": 0.0,
        "axis_mix": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "bass": 0.0,
        "voice": 0.0,
        "v_pitch": 0.5,
        "v_side": 0,
        "v_age": 9.0,
        "pick": 0,
        "lift": 0.0,
        "unfold": 99.0,
        "peek": 0.0,
        "peek_q": 0,
        "pre_dim": 1.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span

    if f.discontinuity:
        st.update(
            clock=0.0, count=0, way=0, jaw=0.0, axis_mix=0.0,
            kick=9.0, snap=9.0, bass=0.0, voice=0.0, v_age=9.0,
            lift=0.0, unfold=99.0, peek=0.0, pre_dim=1.0,
        )

    way_dir = 0 if f.freeze else (-1 if f.reverse else 1)
    st["clock"] += beats * way_dir
    alive = min(1.0, 3.5 * f.energy)
    fold_k = float(f.knob["fold"])
    sec_k = float(f.knob["secret"])
    pinch_fast = f.pad["pinch"].active

    if f.pad["peek"].pressed:
        st["peek"] = 1.0
        st["peek_q"] = 1 - st["peek_q"]
    st["peek"] *= np.exp(-beats / 2.2)

    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    st["voice"] += (h.level - st["voice"]) * (1.0 - np.exp(-dt / (0.03 if h.level > st["voice"] else 0.14)))
    st["v_age"] += beats
    if h.note:
        st["v_age"] = 0.0
        st["v_pitch"] = h.pitch
        st["v_side"] = 1 - st["v_side"]

    step_now = False
    if ear.beat:
        st["count"] += 1
        step_now = True
    if ear.snap and (s.drive > 0.45 or pinch_fast):
        step_now = True
    if step_now and (s.drive > 0.35 or pinch_fast or st["count"] % 2 == 0):
        st["way"] = 1 - st["way"]
        st["jaw"] = 1.0

    st["jaw"] *= np.exp(-beats / (0.38 if s.drive > 0.4 else 0.80))
    st["axis_mix"] += (float(st["way"]) - st["axis_mix"]) * (1.0 - np.exp(-beats / 0.20))

    raging = s.storm > 0.45 and s.drops > 0
    if s.drop:
        st["unfold"] = 0.0
        st["pick"] = s.drops % 2
        st["lift"] = 1.0
    st["unfold"] += beats

    pre_build = (not raging) and (s.togo < 10.0) and (s.since > 16.0)
    if pre_build:
        squeeze = float(np.clip((10.0 - s.togo) / 9.0, 0.0, 1.0))
        want_dim = 0.72 - 0.36 * squeeze
    else:
        want_dim = 1.0
    st["pre_dim"] += (want_dim - st["pre_dim"]) * (1.0 - np.exp(-beats / (0.25 if want_dim < st["pre_dim"] else 0.12)))

    want_lift = 1.0 if raging else 0.0
    st["lift"] += (want_lift - st["lift"]) * (1.0 - np.exp(-beats / (0.16 if want_lift > st["lift"] else 2.2)))

    lift = st["lift"]
    drive = s.drive
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2
    x, y, z = st["x"], st["y"], st["z"]

    # --- 1. THE FOUR PAPER BEAKS (compact top-corner folds with crisp black gaps between them) ---
    bi = st["beak_idx"]
    bd = st["beak_d"]
    bq = st["beak_q"]
    amix = st["axis_mix"]

    # Reach stays well below 1.0 so the four beaks remain four distinct folded pockets
    base_r = (0.42 + 0.10 * drive + 0.22 * lift) * (0.78 + 0.22 * fold_k)
    if pre_build:
        base_r = 0.36 - 0.08 * float(np.clip((10.0 - s.togo) / 9.0, 0.0, 1.0))

    flap_r = np.full(4, base_r, np.float32)
    flap_r[2:] *= (0.72 + 0.24 * lift)  # front two beaks always dominate for the crowd
    if raging and act == 1:
        diag_hi = (st["count"] // 4) % 2
        for q_idx in range(4):
            is_hi = (q_idx in (0, 3)) == (diag_hi == 0)
            flap_r[q_idx] = base_r * (1.16 if is_hi else 0.52)
    elif raging and act == 3:
        # Chatterbox double-time: front pair vs back pair alternate opening wide
        front_hi = (st["count"] % 2) == 0
        flap_r[:2] *= 1.12 if front_hi else 0.65
        flap_r[2:] *= 0.65 if front_hi else 1.05
    if st["peek"] > 0.05:
        flap_r[st["peek_q"]] = min(0.92, flap_r[st["peek_q"]] + 0.30 * st["peek"])

    # Pinching animation: Way 0 lengthens the X-rail beaks & opens the posts; Way 1 pulls down the posts
    # and opens the top X-rail seam to glimpse the rose secret!
    pinch_span = (0.14 + 0.16 * st["jaw"]) * fold_k * (1.0 - 0.55 * lift)
    edge_bias = (
        (1.0 - amix) * np.where(st["beak_is_x"], pinch_span, -0.5 * pinch_span)
        + amix * np.where(st["beak_is_post"] | st["beak_is_z"], pinch_span, -0.6 * pinch_span)
    ).astype(np.float32)
    reach = np.clip(flap_r[bq] + edge_bias, 0.18, 0.92)

    in_beak = np.clip((reach - bd) * 16.0, 0.0, 1.0)
    # Crisp coral paper shell outside, cream inner lip along the fold rim
    rim = np.clip((0.085 - np.abs(bd - reach + 0.04)) * 26.0, 0.0, 1.0)
    front_w = np.where(bq < 2, 1.0, 0.68 + 0.24 * lift).astype(np.float32)
    beak_p = (0.58 + 0.28 * drive + 0.22 * lift) * alive * st["pre_dim"] * front_w

    if lift < 0.85:
        folded_w = 1.0 - 0.85 * lift
        # Outer coral fold
        coral_m = in_beak * np.where(st["beak_outer"], 1.0, 0.30) * beak_p * folded_w
        # Cream inner crease on the non-outer side and lip
        cream_m = np.maximum(rim * 0.90, in_beak * (~st["beak_outer"]) * 0.42 * (0.4 + 0.6 * st["jaw"])) * beak_p * folded_w
        paint(rgb, c["coral"], coral_m, bi)
        paint(rgb, c["cream"], cream_m, bi)

    if pre_build:
        # Crisp counting tick on the front corner being chosen before the drop
        picked_now = st["count"] % 2
        tick_m = (bq == picked_now) * in_beak * (0.45 + 0.55 * st["jaw"]) * 0.72 * alive
        paint(rgb, c["cream"], tick_m, bi)

    # --- 2. GLIMPSES OF THE ROSE SECRET (between the pinched front beaks before drop) ------------
    if lift < 0.85:
        ft = st["front_top"]
        # Secret peeks in the center of the front top rail when Way 1 opens the seam (or on bass)
        glimpse_w = 0.16 + 0.26 * (amix * (0.4 + 0.6 * st["jaw"]) + 0.5 * st["bass"])
        glimpse_m = np.clip((glimpse_w - np.abs(x[ft])) * 14.0, 0.0, 1.0)
        glimpse_p = (0.35 + 0.65 * st["bass"] + 0.30 * st["jaw"]) * (1.0 - 0.85 * lift) * sec_k * alive * st["pre_dim"]
        paint(rgb, c["rose"], glimpse_m * glimpse_p, ft)

    if st["peek"] > 0.04:
        pm = (bq == st["peek_q"]) * np.clip((0.76 - bd) * 14.0, 0.0, 1.0)
        paint(rgb, c["rose"], pm * st["peek"] * 0.95 * sec_k * alive, bi)
        paint(rgb, c["blush"], (bq == st["peek_q"]) * (bd < 0.26) * st["peek"] * 0.75 * alive, bi)

    # --- 3. THE DROP: FLAP LIFTS ALL THE WAY BACK -> SAME ROSE GLOW UNDER EVERY FLAP -------------
    if st["unfold"] < 3.6:
        d_orig = np.minimum(st["top_d"][0], st["top_d"][1]) if second else st["top_d"][st["pick"]]
        front_w_d = 0.20 + 1.45 * st["unfold"]
        behind = front_w_d - d_orig
        peel = np.clip(behind * 18.0, 0.0, 1.0) * np.clip(1.0 - behind / 0.34, 0.0, 1.0)
        fade_w = float(np.clip((3.6 - st["unfold"]) / 1.4, 0.0, 1.0))
        paint(rgb, c["cream"], peel * 0.92 * fade_w * alive)
        paint(rgb, c["rose"], peel * 0.65 * fade_w * alive)

    if lift > 0.03:
        if act != 2:
            # Lifted beaks: rich saturated rose interior under every flap, coral paper collar folded back!
            pocket_r = np.clip(flap_r[bq] + 0.06 * ear.thump + 0.08 * st["bass"], 0.25, 0.82)
            pocket = np.clip((pocket_r - bd) * 15.0, 0.0, 1.0)
            if act == 3:
                stripe = 0.45 + 0.55 * np.sin(np.pi * st["clock"] * 2.0 - 4.2 * bd)
                pocket *= (stripe > 0.35).astype(np.float32) * stripe
            # Saturated rose fills the pocket; pale blush strictly in the inner heart (no whiteout!)
            rose_p = (0.72 + 0.24 * ear.thump + 0.22 * st["bass"]) * lift * sec_k * alive * front_w
            paint(rgb, c["rose"], pocket * rose_p, bi)
            heart_r = (0.20 if not second else 0.28) + 0.07 * ear.thump
            heart = np.clip((heart_r - bd) * 20.0, 0.0, 1.0)
            paint(rgb, c["blush"], heart * 0.62 * lift * alive * np.where(bq < 2, 1.0, 0.45), bi)
            # Crisp folded-back coral paper collar + thin cream crease at the rim
            collar = np.clip((0.085 - np.abs(bd - pocket_r - 0.045)) * 22.0, 0.0, 1.0)
            paint(rgb, c["coral"], collar * 0.95 * lift * alive * front_w, bi)
            crease_lip = np.clip((0.035 - np.abs(bd - pocket_r)) * 40.0, 0.0, 1.0)
            paint(rgb, c["cream"], crease_lip * 0.65 * lift * alive * front_w, bi)

            if act == 1:
                # Cascading rose paper strips stepping down the two front posts from the lifted flaps
                fp = st["front_posts"]
                casc = (y[fp] * 1.6 + st["clock"] * 0.72) % 1.0
                strip = np.clip((0.18 - np.abs(casc - 0.5)) * 18.0, 0.0, 1.0)
                paint(rgb, c["rose"], strip * (0.65 + 0.35 * st["bass"]) * lift * sec_k * alive, fp)
        else:
            # Scene 2: Paper unfolded flat into sharp origami diamond creases on front & sides (sparse & stark)
            oi = st["origami_idx"]
            spin_d = (st["diamond"][oi] * 1.25 - st["clock"] * 0.45) % 1.0
            band = np.clip((0.14 - np.abs(spin_d - 0.5)) * 22.0, 0.0, 1.0)
            crease = np.clip((0.045 - np.abs(spin_d - 0.5)) * 44.0, 0.0, 1.0)
            fw = np.where(z[oi] > 0.65, 1.0, 0.65).astype(np.float32)
            paint(rgb, c["rose"], band * (0.78 + 0.25 * st["bass"]) * fw * lift * sec_k * alive, oi)
            paint(rgb, c["coral"], np.clip((0.11 - np.abs(spin_d - 0.16)) * 24.0, 0.0, 1.0) * 0.80 * fw * lift * alive, oi)
            paint(rgb, c["cream"], crease * (0.65 + 0.30 * ear.thump) * fw * lift * alive, oi)

    # --- 4. DRUMS & BASS (crisp, punchy, localized shapes on high s.drive) -----------------------
    go = drive * alive * st["pre_dim"]
    if go > 0.08:
        # Kick: crisp crease bolt shooting down the two front posts (plus back posts in drop)
        if st["kick"] < 0.95:
            p_idx = st["all_posts"] if raging else st["front_posts"]
            py = (1.0 - y[p_idx]) * 0.5
            gap = 2.2 * st["kick"] - py
            bolt = np.clip(gap * 18.0, 0.0, 1.0) * np.clip(1.0 - gap / 0.26, 0.0, 1.0)
            paint(rgb, c["cream"], bolt * (0.78 + 0.18 * lift) * go, p_idx)

        # Snare: crisp cream paper-fold shear flying outward across the front bottom rail (and front top in drop)
        if st["snap"] < 0.85:
            fb = st["front_bot"]
            spread = np.abs(x[fb]) - st["snap"] * 1.45
            shear = np.clip((0.14 - np.abs(spread)) * 24.0, 0.0, 1.0) * float(np.clip(1.0 - st["snap"] / 0.85, 0.0, 1.0))
            paint(rgb, c["cream"], shear * 0.95 * go, fb)
            if raging:
                ft = st["front_top"]
                sp2 = np.abs(x[ft]) - st["snap"] * 1.45
                sh2 = np.clip((0.14 - np.abs(sp2)) * 24.0, 0.0, 1.0) * float(np.clip(1.0 - st["snap"] / 0.85, 0.0, 1.0))
                paint(rgb, c["coral"], sh2 * 0.85 * go, ft)

        # Bass: tight rose pulse in the center of the front bottom rail (wider & on side bottoms in drop)
        b_idx = st["bot_rails"] if raging else st["front_bot"]
        bu = x[b_idx] if not raging else st["face_u"][b_idx]
        half_w = (0.16 + 0.44 * st["bass"]) * (1.0 if not raging else 1.15)
        roll = np.clip((half_w - np.abs(bu)) * 14.0, 0.0, 1.0)
        b_front = 1.0 if not raging else np.where(z[b_idx] > 0.5, 1.0, np.where(z[b_idx] > -0.5, 0.62, 0.0)).astype(np.float32)
        paint(rgb, c["rose"], roll * (0.45 + 0.55 * st["bass"]) * sec_k * go * b_front, b_idx)

    # Dim non-hero slightly when the vocal shines, then apply Score blackout
    rgb *= (1.0 - 0.30 * h.shine * (1.0 - 0.4 * lift)) * s.light

    # --- 5. HERO: MOKO'S VOCAL (crisp blush-cream secret peeking cleanly on the front face) ------
    v_env = max(st["voice"] * 0.90, float(np.exp(-st["v_age"] / 0.72)) * 0.92)
    if v_env > 0.12 and alive > 0.05:
        fp = st["front_posts"]
        # Pitch rides cleanly along the active front post; alternates right/left on each vocal phrase
        want_x = 1.0 if st["v_side"] == 0 else -1.0
        on_side = (x[fp] * want_x > 0.0).astype(np.float32)
        vy = -0.68 + 1.42 * st["v_pitch"]
        bar = np.clip((0.26 + 0.14 * v_env - np.abs(y[fp] - vy)) * 18.0, 0.0, 1.0) * on_side
        core = np.clip((0.10 - np.abs(y[fp] - vy)) * 28.0, 0.0, 1.0) * on_side
        hp = v_env * alive * s.hero_light * (0.85 + 0.20 * lift)
        paint(rgb, c["blush"], bar * hp * 0.85, fp)
        paint(rgb, c["cream"], core * hp * 0.90, fp)
        # Short crisp note flash on the front top rail near that beak
        if st["v_age"] < 0.60:
            ft = st["front_top"]
            vx = want_x * 0.48
            glide = np.clip((0.20 - np.abs(x[ft] - vx)) * 20.0, 0.0, 1.0) * float(np.exp(-st["v_age"] / 0.35))
            paint(rgb, c["blush"], glide * 0.82 * alive * s.hero_light, ft)
