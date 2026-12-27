"""A high dive into a very small tub: a scarlet diver climbs the front-right ladder rung by rung,
hesitates near the top to glance down at the tiny tin ring holding a saucer of turquoise far below,
steps back, and climbs again.

In the build the diver steps out to the center of the top front rail while the cube hushes around it.
At the drop it plunges in one clean scarlet streak into the tub, and an impossible crown of turquoise
water and white foam erupts up all four sides and rains back down the posts. Later scenes rock a
tilted tidal bowl across the frame, fire expanding splash rings on every kick, and launch repeat
dives on the second drop."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin, turned

API = 1
SONG = {"title": "Splash", "artist": "Sub Focus", "bpm": 174.0, "seconds": 242}
SWATCHES = {
    "scarlet": "#ff1c14",
    "tin": "#b8cad8",
    "water": "#00e6d2",
    "deep": "#006494",
    "foam": "#e6fffc",
}
KNOBS = {
    "splash": Knob(1.0, 0.3, 1.8),
    "rain": Knob(1.0, 0.2, 2.0),
}
PADS = {
    "dive": Pad("fire", "scarlet"),
    "surge": Pad("hold", "water"),
}


def add(rgb, col, mask, idx=None):
    lit = np.flatnonzero(mask > 0.006)
    if lit.size:
        w = mask[lit].astype(np.float32)
        target = lit if idx is None else idx[lit]
        for ch in range(3):
            rgb[target, ch] += col[ch] * w


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), axis=1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    front = z > 0.25
    front_hi = z > 0.72
    posts = at.post
    rails = cube.rails

    ladder_post = np.flatnonzero(posts & front & (x > 0))
    other_fpost = np.flatnonzero(posts & front & (x < 0))
    all_posts = np.flatnonzero(posts)
    bot_front = np.flatnonzero(rails & front_hi & (y < -0.72))
    bot_all = np.flatnonzero(rails & (y < -0.72))
    top_front = np.flatnonzero(rails & front_hi & (y > 0.72))
    top_all = np.flatnonzero(rails & (y > 0.72))
    diags = np.flatnonzero(cube.diagonals)
    front_idx = np.flatnonzero(front)

    # Distance from the tiny tub centered at bottom front (0, -1, 0.85)
    tub_pt = np.array([0.0, -1.0, 0.85], dtype=np.float32)
    tub_dist = np.linalg.norm(p - tub_pt, axis=1).astype(np.float32)
    # Radial angle around the cube for crown scallops
    around = (at.around * (2.0 * np.pi)).astype(np.float32)

    return {
        "hero": Hero("lead", 300, 1100),
        "score": Score(),
        "at": at,
        "p": p,
        "xyz": cube.xyz.astype(np.float32),
        "x": x,
        "y": y,
        "z": z,
        "around": around,
        "lane": at.lane.astype(np.float32),
        "grain": at.grain.astype(np.float32),
        "tub_dist": tub_dist,
        "ladder_post": ladder_post,
        "other_fpost": other_fpost,
        "all_posts": all_posts,
        "bot_front": bot_front,
        "bot_all": bot_all,
        "top_front": top_front,
        "top_all": top_all,
        "diags": diags,
        "front_idx": front_idx,
        # Diver & splash state
        "clock": 0.0,
        "rung": 1,
        "diver_y": -0.75,
        "diver_x": 1.0,
        "hesitate": 0.0,
        "glance": 9.0,
        "plunge": 99.0,  # beats since dive started
        "crown": 99.0,   # beats since splash impact
        "rain_y": 0.0,
        "kick": 0.0,
        "snare": 0.0,
        "bass": 0.0,
        "ripple": 9.0,
        "slosh": 0.0,
        "pad_cd": 0.0,
        "note_pulse": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    k_splash = float(f.knob["splash"])
    k_rain = float(f.knob["rain"])

    if f.discontinuity:
        st.update(
            rung=1, diver_y=-0.75, diver_x=1.0, hesitate=0.0, glance=9.0,
            plunge=99.0, crown=99.0, kick=0.0, snare=0.0, bass=0.0, ripple=9.0,
        )

    alive = min(1.0, 0.20 + 3.0 * f.energy)
    st["clock"] += beats * way
    st["pad_cd"] = max(0.0, st["pad_cd"] - dt)
    st["glance"] += beats
    st["plunge"] += beats
    st["crown"] += beats
    st["ripple"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.14)))
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.52)
    st["snare"] = 1.0 if ear.snap else st["snare"] * np.exp(-beats / 0.45)
    st["note_pulse"] = 1.0 if h.note else st["note_pulse"] * np.exp(-beats / 0.40)

    if ear.kick:
        st["ripple"] = 0.0

    # Detect build poised on the board and drop splash
    poised = 0.0 < s.togo < 12.0 and s.since > 8.0
    poise = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0)) if poised else 0.0
    raging = (s.storm > 0.50 and s.drops > 0) or (s.since < 28.0 and s.drops > 0)
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2
    drive = s.drive

    # Trigger dive & splash on drop or fire pad (crown erupts 0.28 beats after plunge starts so scarlet streak reads first!)
    if s.drop:
        st["plunge"] = 0.0
        st["crown"] = -0.28
        st["diver_y"] = 0.96
        st["diver_x"] = 0.0
    if f.pad["dive"].pressed and st["pad_cd"] <= 0.0:
        st["pad_cd"] = 0.45
        st["plunge"] = 0.0
        st["crown"] = -0.28

    # In later drop scenes (act 3 or 2nd+ drop), re-launch a fresh dive every 16 beats
    if raging and ear.beat and (act == 3 or second) and (ear.beats % 16 == 0) and st["plunge"] > 6.0:
        st["plunge"] = 0.0
        st["crown"] = -0.28

    hold_surge = bool(f.pad["surge"].held)

    # --- Diver climb & hesitation logic when not plunging ---
    if not raging and not poised:
        if ear.beat:
            if st["hesitate"] > 0.0:
                st["hesitate"] -= 1.0
                if st["hesitate"] <= 0.0:
                    # Thinks better of it, backs down 2 rungs!
                    st["rung"] = max(2, st["rung"] - 2)
            else:
                step = 1 if (drive > 0.45 or ear.beats % 2 == 0) else 0
                st["rung"] = min(8, st["rung"] + step)
                if st["rung"] >= 8:
                    # Reaches top, looks down nervously, then backs down
                    st["hesitate"] = 2.0
                    st["glance"] = 0.0
        if h.note and st["hesitate"] <= 0.0:
            st["rung"] = min(8, st["rung"] + 1)
            if st["rung"] >= 8:
                st["hesitate"] = 2.0
                st["glance"] = 0.0
        target_y = -0.82 + 1.72 * (st["rung"] / 8.0)
        target_x = 1.0
    elif poised:
        # Climbs all the way to the top and steps out onto the high diving board (x -> 0)
        target_y = 0.96
        target_x = max(0.0, 1.0 - 1.25 * poise)
        if s.togo < 2.0 and st["glance"] > 1.5:
            st["glance"] = 0.0
    else:
        # During the plunge (first 0.7 beats): rockets straight down!
        if st["plunge"] < 0.85:
            frac = min(1.0, st["plunge"] / 0.75)
            target_y = 0.96 - 1.96 * (frac * frac)
            target_x = 0.0
        else:
            # Climbs back up subtly during the storm to prepare the next dive
            target_y = -0.82 + 1.72 * ((st["clock"] * 0.12) % 1.0)
            target_x = 1.0

    follow = 1.0 - np.exp(-beats / (0.08 if st["plunge"] < 1.0 else 0.25))
    st["diver_y"] += (target_y - st["diver_y"]) * follow
    st["diver_x"] += (target_x - st["diver_x"]) * (1.0 - np.exp(-beats / 0.30))

    x, y, z = st["x"], st["y"], st["z"]
    scarlet, tin, water, deep, foam = c["scarlet"], c["tin"], c["water"], c["deep"], c["foam"]
    build_hold = 1.0 - 0.74 * poise

    # --- 1. THE TINY TIN TUB & SAUCER OF TURQUOISE (bottom front) ---
    # Small tin ring on the bottom front rail, turquoise saucer shimmering inside it
    bf_x = x[st["bot_front"]]
    saucer = np.clip((0.46 + 0.16 * st["bass"] - np.abs(bf_x)) * 8.0, 0.0, 1.0)
    rim = np.clip((0.09 - np.abs(np.abs(bf_x) - (0.50 + 0.14 * st["bass"]))) * 22.0, 0.0, 1.0)
    shimmer = 0.65 + 0.35 * np.sin(8.0 * bf_x - 3.5 * st["clock"])
    tub_pow = alive * (0.85 if not poised else (0.55 + 0.35 * (1.0 - poise)))
    add(rgb, water, saucer * shimmer * tub_pow * 0.95, st["bot_front"])
    add(rgb, tin, rim * tub_pow * 0.95, st["bot_front"])

    # --- 2. THE LADDER ON THE FRONT-RIGHT POST (and pre-drop drive action!) ---
    lp_y = y[st["ladder_post"]]
    rung_wave = np.abs(((lp_y + 0.85) * 4.5) % 1.0 - 0.5)
    rungs = np.clip((0.14 - rung_wave) * 18.0, 0.0, 1.0)
    add(rgb, tin, rungs * (0.45 + 0.35 * drive) * alive * build_hold, st["ladder_post"])

    # Hesitation glance: a downward warning ripple along the ladder post when diver looks down
    if st["glance"] < 2.2 and not raging:
        g_y = 0.90 - 0.95 * st["glance"]
        g_line = np.clip((0.14 - np.abs(lp_y - g_y)) * 12.0, 0.0, 1.0) * np.exp(-st["glance"] / 1.2)
        add(rgb, scarlet * 0.65 + foam * 0.35, g_line * 0.85 * alive, st["ladder_post"])

    # Before the drop, while drums/drive are high (33-55s, 110-140s):
    # Kick sends turquoise splash ripples out from the tub along bottom rails & up front posts;
    # Snare flashes tin-rim clangs on front diagonals & top front corners;
    # Bass swells deep turquoise reflections on both front posts!
    if not raging and drive > 0.15:
        rip_r = 0.35 + 1.85 * st["ripple"]
        rip_shell = np.clip((0.20 - np.abs(st["tub_dist"] - rip_r)) * 10.0, 0.0, 1.0) * np.exp(-st["ripple"] / 1.1)
        f_bias = np.where(z > 0.25, 1.0, 0.32).astype(np.float32)
        add(rgb, water, rip_shell * f_bias * drive * 0.85 * alive * build_hold)

        # Bass swell rising from the tub up both front posts
        swell_h = -0.95 + 1.35 * st["bass"] * drive
        swell = np.clip((swell_h - y[st["front_idx"]]) * 4.5, 0.0, 1.0) * (0.35 + 0.65 * st["bass"])
        add(rgb, deep * 0.6 + water * 0.4, swell * drive * 0.68 * alive * build_hold, st["front_idx"])

        # Snare clang on front diagonals + left front post counter-splash
        if st["snare"] > 0.05:
            d_front = (z[st["diags"]] > 0.15).astype(np.float32)
            add(rgb, foam * 0.6 + tin * 0.4, d_front * st["snare"] * drive * 0.90 * alive * build_hold, st["diags"])
            splash_l = np.clip((0.35 + 0.65 * st["snare"] - (y[st["other_fpost"]] + 1.0)) * 5.0, 0.0, 1.0)
            add(rgb, water, splash_l * st["snare"] * drive * 0.80 * alive * build_hold, st["other_fpost"])

    # --- 3. THE DROP: GIANT CROWN OF WATER SLAPPING ALL FOUR SIDES & RAINING BACK! ---
    if raging or hold_surge or (0.0 <= st["crown"] < 4.0):
        c_age = max(0.0, st["crown"])
        erupting = 0.0 <= st["crown"] < 4.5
        drop_pow = (1.0 if hold_surge else max(s.storm, 0.90 if s.since < 28.0 else 0.0, np.exp(-c_age / 1.8) if erupting else 0.0)) * alive
        # Hold the water slightly lower during the 0.28-beat scarlet plunge so the red streak slices clean black air!
        plunge_clear = 0.25 if st["crown"] < 0.0 else 1.0
        face_w = np.where(z > 0.15, 1.0, 0.70 if (second or act >= 2) else 0.54).astype(np.float32) * plunge_clear

        # Initial giant crown eruption on the first 4.5 beats of impact!
        if erupting:
            rise = 1.0 - np.exp(-c_age / 0.50)
            scallop = 0.26 * np.sin(8.0 * st["around"] + 1.5 * c_age)
            crest_y = np.clip((-0.95 + 2.10 * rise * k_splash) + scallop, -0.95, 1.00)
            # Vivid turquoise crown body + thin crisp foam lip (avoid clipping to pure white!)
            rim_band = np.clip((0.10 - np.abs(y - crest_y)) * 18.0, 0.0, 1.0)
            sheet = np.clip((crest_y - y) * 6.0, 0.0, 1.0) * np.clip((y - (crest_y - 0.62)) * 5.0, 0.0, 1.0)
            fade_c = float(np.clip((4.5 - c_age) / 1.5, 0.0, 1.0))
            add(rgb, water, sheet * (1.0 - 0.55 * rim_band) * face_w * 0.92 * drop_pow * fade_c)
            add(rgb, deep, np.clip((crest_y - 0.45 - y) * 5.0, 0.0, 1.0) * np.clip((y - (crest_y - 0.95)) * 5.0, 0.0, 1.0) * face_w * 0.72 * drop_pow * fade_c)
            add(rgb, foam, rim_band * face_w * 0.78 * drop_pow * fade_c)

        # Sustained drop acts (vivid turquoise + deep teal + crisp foam crests!)
        if (raging or hold_surge) and st["crown"] >= 0.0:
            if act == 0 or act == 3:
                crest_base = (-0.18 + 0.92 * st["kick"] + 0.32 * st["bass"]) * k_splash
                scallop = 0.24 * np.sin(6.0 * st["around"] - 2.2 * st["clock"])
                crest_y = np.clip(crest_base + scallop, -0.85, 0.96)
                crown_body = np.clip((crest_y - y) * 7.0, 0.0, 1.0) * np.clip((y - (crest_y - 0.56)) * 6.0, 0.0, 1.0)
                crown_foam = np.clip((0.085 - np.abs(y - crest_y)) * 20.0, 0.0, 1.0)
                add(rgb, water, crown_body * (1.0 - 0.6 * crown_foam) * face_w * (0.78 + 0.28 * st["kick"]) * drop_pow)
                add(rgb, foam, crown_foam * face_w * (0.68 + 0.28 * st["kick"]) * drop_pow)
                pool = (0.35 + 0.65 * st["bass"]) * drop_pow
                add(rgb, deep * 0.55 + water * 0.45, pool * np.where(z[st["bot_all"]] > 0.15, 0.90, 0.50), st["bot_all"])

            elif act == 1:
                tilt = 0.48 * np.sin(st["clock"] * 0.85) + 0.18 * st["snare"]
                yaw = 0.35 * np.cos(st["clock"] * 0.42)
                q = turned(st["xyz"], yaw=yaw, pitch=tilt * 0.6, roll=tilt, at=(0.0, -0.15 + 0.30 * st["kick"], 0.0))
                surf_d = q[:, 1]
                wave_skin = skin(surf_d, 0.20 * k_splash)
                foam_lip = skin(surf_d, 0.055)
                trough = np.clip((-surf_d - 0.05) * 4.0, 0.0, 1.0) * np.clip((0.65 + surf_d) * 3.0, 0.0, 1.0)
                add(rgb, deep, trough * face_w * 0.78 * drop_pow)
                add(rgb, water, wave_skin * (1.0 - 0.6 * foam_lip) * face_w * 0.92 * drop_pow)
                add(rgb, foam, foam_lip * face_w * (0.65 + 0.25 * st["kick"]) * drop_pow)

            else:
                ring_r = (0.25 + 2.2 * (st["ripple"] % 1.4)) * k_splash
                ring1 = np.clip((0.18 - np.abs(st["tub_dist"] - ring_r)) * 12.0, 0.0, 1.0)
                rim1 = np.clip((0.05 - np.abs(st["tub_dist"] - ring_r)) * 24.0, 0.0, 1.0)
                ring2 = np.clip((0.14 - np.abs(st["tub_dist"] - (ring_r - 0.85))) * 14.0, 0.0, 1.0) * (ring_r > 0.9)
                add(rgb, water, ring1 * (1.0 - 0.6 * rim1) * face_w * 0.92 * drop_pow)
                add(rgb, foam, rim1 * face_w * 0.72 * drop_pow)
                add(rgb, deep * 0.45 + water * 0.55, ring2 * face_w * 0.80 * drop_pow)

            # RAINBACK: vivid turquoise droplets with bright tips falling down all 4 posts
            st["rain_y"] += beats * way * (1.35 + 0.85 * ear.air) * k_rain
            py_p = y[st["all_posts"]]
            pl_p = st["lane"][st["all_posts"]]
            drop_phase = (py_p * 1.4 + st["rain_y"] + pl_p * 2.7) % 1.0
            bead = np.exp(-drop_phase / (0.14 * min(1.5, k_rain))) * (drop_phase < 0.42)
            p_front = np.where(z[st["all_posts"]] > 0.15, 1.0, 0.58).astype(np.float32)
            rain_amp = (0.48 + 0.48 * ear.air + 0.30 * st["snare"]) * drop_pow
            add(rgb, water * 0.78 + foam * 0.22, bead * p_front * rain_amp * 0.85, st["all_posts"])

            # Snare slaps aqua-foam bursts across front diagonals & top front rail
            if st["snare"] > 0.05:
                d_m = np.where(z[st["diags"]] > 0.10, 1.0, 0.38).astype(np.float32)
                add(rgb, water * 0.45 + foam * 0.55, d_m * st["snare"] * 0.85 * drop_pow, st["diags"])
                tf_wave = 0.4 + 0.6 * np.sin(5.0 * x[st["top_front"]] + 3.0 * st["clock"])
                add(rgb, water * 0.60 + foam * 0.40, tf_wave * st["snare"] * 0.75 * drop_pow, st["top_front"])

    # Dim world cleanly into the drop
    rgb *= s.light

    # --- 4. THE HERO: THE SCARLET DIVER & THE CLEAN PLUNGE STREAK! ---
    hero_pow = alive * s.hero_light
    if st["plunge"] < 1.35:
        # ONE CLEAN SCARLET STREAK falling straight down the front posts into the tub (pure crimson, cuts through water!)
        head_y = st["diver_y"]
        tail = np.clip((y - head_y) * 6.0, 0.0, 1.0) * np.clip((1.05 - (y - head_y)) * 4.0, 0.0, 1.0)
        head = np.clip((0.20 - np.abs(y - head_y)) * 16.0, 0.0, 1.0)
        streak_fade = float(np.clip((1.35 - st["plunge"]) / 0.55, 0.0, 1.0))
        front_posts = np.flatnonzero(st["at"].post & (z > 0.25))
        streak_m = np.clip((head + 0.82 * tail)[front_posts] * streak_fade, 0.0, 1.0)
        # Carve out background behind the streak so scarlet reads PURE RED, not washed-out white!
        rgb[front_posts] *= (1.0 - 0.88 * streak_m)[:, None]
        add(rgb, scarlet, streak_m * 1.25 * hero_pow, front_posts)
        # Scarlet impact core right inside the tub at bottom front center
        imp = np.clip((0.46 - np.abs(x[st["bot_front"]])) * 6.0, 0.0, 1.0) * streak_fade
        rgb[st["bot_front"]] *= (1.0 - 0.80 * imp)[:, None]
        add(rgb, scarlet, imp * 1.15 * hero_pow, st["bot_front"])
    elif poised:
        # Scarlet diver poised right out on the top front diving board, pulsing with nerve!
        dx = x[st["top_front"]] - st["diver_x"]
        dot = np.clip((0.16 - np.abs(dx)) * 18.0, 0.0, 1.0)
        pulse = 0.85 + 0.45 * max(h.level, st["note_pulse"], 0.5 + 0.5 * np.sin(st["clock"] * 6.0))
        rgb[st["top_front"]] *= (1.0 - 0.85 * dot)[:, None]
        add(rgb, scarlet, dot * pulse * hero_pow * 1.25, st["top_front"])
    else:
        # Bold vivid scarlet diver climbing the front-right ladder (suppresses tin behind it so it pops!)
        dy = y[st["ladder_post"]] - st["diver_y"]
        dot = np.clip((0.18 - np.abs(dy)) * 16.0, 0.0, 1.0)
        glow = (0.95 + 0.35 * max(h.level, st["note_pulse"])) * hero_pow
        rgb[st["ladder_post"]] *= (1.0 - 0.90 * dot)[:, None]
        add(rgb, scarlet, dot * glow * 1.25, st["ladder_post"])

        # During the storm, hero synth/vocal notes launch a crisp scarlet cannonball dot along the top front rail!
        if raging and (h.on or st["note_pulse"] > 0.12):
            arc_x = (h.pitch * 1.6 - 0.8) * np.cos(st["clock"] * 0.5)
            ball_d = np.abs(x[st["top_front"]] - arc_x)
            ball_m = np.clip((0.22 - ball_d) * 14.0, 0.0, 1.0) * max(h.level, st["note_pulse"])
            rgb[st["top_front"]] *= (1.0 - 0.85 * ball_m)[:, None]
            add(rgb, scarlet, ball_m * 1.20 * hero_pow, st["top_front"])

    f.light("dive", scarlet, 0.35 + 0.65 * (1.0 if st["plunge"] < 2.0 else st["note_pulse"]))
    f.light("surge", water, 0.30 + 0.70 * (1.0 if (raging or hold_surge) else st["bass"]))
