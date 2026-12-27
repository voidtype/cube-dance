"""The last short days before the polar night. A tangerine sun rises over the rim and runs a low flat arc
across the front and vaulted sides of the cube, leaving a rib of cooling copper over deep blue snow-light.
Each day's arc is laid inside the one before, shorter and lower, while the voice holds on to every cooling
rib. Soon only a bright tangerine bead bobs up and down on the dark rim.

At the drop the sun never comes: the bottom rim goes dark and all six old autumn arcs ignite at once
overhead in blazing tangerine and copper, then extinguish one by one from the longest outer arc inward as
deep arctic blue snow-light rolls in on the sub-bass. Later scenes sweep polar blue aurora waves across the
upper frame, race twin solstice suns through the nested ribs, and cascade the whole autumn sky on later drops."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Out of Time",
    "artist": "Monrroe, Zara Kershaw",
    "bpm": 174.0,
    "seconds": 231,
}
SWATCHES = {
    "sun": "#ff6604",
    "bead": "#ffcf66",
    "copper": "#d4340a",
    "snow": "#0c4eff",
    "ice": "#68bfff",
}
KNOBS = {
    "autumn": Knob(1.0, 0.3, 1.6),
    "frost": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "relight": Pad("fire", "sun"),
    "night": Pad("hold", "snow"),
}

# Six nested autumn arc radii from the bottom-centre horizon origin (longest outer -> shortest inner bead)
ARC_RADII = np.array([2.16, 1.80, 1.46, 1.14, 0.80, 0.42], np.float32)


def paint(rgb, col, mask, idx=None):
    lit = np.flatnonzero(mask > 0.012)
    if lit.size:
        w = mask[lit].astype(np.float32)
        target = lit if idx is None else idx[lit]
        for k in range(3):
            rgb[target, k] += col[k] * w


def blend(rgb, col, alpha, idx=None):
    lit = np.flatnonzero(alpha > 0.02)
    if lit.size:
        a = np.clip(alpha[lit], 0.0, 1.0).astype(np.float32)
        target = lit if idx is None else idx[lit]
        inv = 1.0 - 0.85 * a
        for k in range(3):
            rgb[target, k] = rgb[target, k] * inv + col[k] * a


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Radial distance from the bottom-centre horizon anchor (0, -1.08), gently recessed with depth
    # so nested arcs curve smoothly across the front face and echo cleanly along the sides!
    arch_r = np.hypot(x, y + 1.08).astype(np.float32)
    # Angle along each arc from left (-pi/2 -> 0) over top (0 -> 0.5) to right (+pi/2 -> 1)
    arch_u = (0.5 + np.arctan2(x, np.maximum(0.02, y + 1.08)) / np.pi).astype(np.float32)

    # Precompute each of the 6 nested rib masks (front face + front-half of side vault, back stays dark!)
    # Each rib is strongest on the front (z > 0.3) and gracefully wraps partway back into the cube
    front_vault = np.where(z > 0.45, 1.0, np.where(z > -0.35, 0.58, 0.18)).astype(np.float32)
    # Slight z-depth offset per day so ribs feel truly layered in 3D space
    ribs = []
    for k, r0 in enumerate(ARC_RADII):
        # Outer arcs reach cleanly along the side vault; inner short arcs stay tight on the front face
        z_reach = -0.55 + 0.18 * k
        depth_w = np.where(z > 0.45, 1.0, np.where(z > z_reach, 0.62, 0.0)).astype(np.float32)
        dist = np.abs(arch_r - r0)
        idx = np.flatnonzero((dist < 0.26) & (depth_w > 0.01))
        ribs.append((idx, dist[idx].astype(np.float32), arch_u[idx].astype(np.float32), depth_w[idx]))

    # Bottom rim (front + sides) for snow-light & the tiny bobbing sun bead
    rim_idx = np.flatnonzero(y < -0.78)
    front_rim = np.flatnonzero(cube.rails & (y < -0.78) & (z > 0.72))
    front_top = np.flatnonzero(cube.rails & (y > 0.78) & (z > 0.72))
    front_posts = np.flatnonzero(cube.posts & (z > 0.55))
    top_corners = np.flatnonzero(cube.corners & (y > 0.5))
    posts = np.flatnonzero(cube.posts)

    return {
        "hero": Hero("voice", 300, 820),
        "score": Score(),
        "at": at,
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "arch_r": arch_r,
        "arch_u": arch_u,
        "front_vault": front_vault,
        "ribs": ribs,
        "rim_idx": rim_idx,
        "front_rim": front_rim,
        "front_top": front_top,
        "front_posts": front_posts,
        "top_corners": top_corners,
        "posts": posts,
        "clock": 0.0,
        "polar": 0.0,
        "day": 0,
        "sun_u": 0.0,
        "rib_heat": np.zeros(6, np.float32),
        "peel": 0.0,
        "relight_cd": 9.0,
        "kick": 9.0,
        "snare": 9.0,
        "bass": 0.0,
        "voice": 0.0,
        "vocal_flare": 0.0,
        "twin": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["rib_heat"][:] = 0.0
        st.update(polar=0.0, day=0, sun_u=0.0, peel=0.0, kick=9.0, snare=9.0, bass=0.0, voice=0.0, vocal_flare=0.0, twin=0.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    autumn_k = f.knob["autumn"]
    frost_k = f.knob["frost"]
    night_hold = f.pad["night"].held
    st["clock"] += beats * way
    alive = min(1.0, 0.16 + 3.2 * f.energy)

    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap else st["snare"] + beats
    st["relight_cd"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    st["voice"] += (h.level - st["voice"]) * (1.0 - np.exp(-dt / (0.04 if h.level > st["voice"] else 0.22)))

    if h.note:
        st["vocal_flare"] = 1.0
    st["vocal_flare"] *= np.exp(-beats / 1.1)

    raging = (s.storm > 0.34 and s.calm < 7.0 and s.drops > 0) or (s.since < 28 and s.drops > 0)
    approaching = (s.togo < 16.0 and s.since > 18.0)
    goal_polar = 0.0 if approaching else (1.0 if raging else 0.0)

    if s.drop:
        st["polar"] = 1.0
        st["peel"] = 0.0
        # All six old autumn arcs ignite at once overhead!
        st["rib_heat"][:] = 1.25

    st["polar"] += (goal_polar - st["polar"]) * (1.0 - np.exp(-beats / (0.16 if goal_polar > st["polar"] else 1.2)))

    if f.pad["relight"].pressed and st["relight_cd"] > 0.45:
        st["relight_cd"] = 0.0
        st["rib_heat"][:] = 1.2
        st["peel"] = 0.0

    x, y, z = st["x"], st["y"], st["z"]
    polar = st["polar"]
    dusk = 1.0 - polar
    k_punch = float(np.exp(-st["kick"] / 0.28))
    s_punch = float(np.exp(-st["snare"] / 0.30))

    # =========================================================================
    # MODE 1: THE LAST SHORT DAYS BEFORE POLAR NIGHT (nested shortening arcs!)
    # =========================================================================
    if dusk > 0.02:
        # Advance through progressively shorter days (0 -> 5) as the drop nears
        if s.togo < 44.0:
            prog = float(np.clip((44.0 - s.togo) / 36.0, 0.0, 1.0))
            target_day = min(5, int(prog * 6.0))
        else:
            target_day = min(4, int(st["clock"] // 12) % 5)

        if target_day != st["day"]:
            st["day"] = target_day
            st["sun_u"] = 0.0
        day = st["day"]

        # Shorter days run faster across their smaller arc
        day_speed = (0.12 + 0.05 * day) * (1.0 + 0.55 * s.drive)
        st["sun_u"] = (st["sun_u"] + beats * day_speed * way) % 1.0

        # Hold the final 10 beats before drop tight & dark (just the bobbing bead on the rim!)
        build_dim = 1.0
        if s.togo < 10.0:
            build_dim = float(np.clip(0.32 + 0.68 * (s.togo / 10.0), 0.28, 1.0))
        w_dusk = dusk * alive * build_dim

        # Deep arctic blue snow-light along the bottom snowbank & lower side edges
        if frost_k > 0.02:
            ri = st["rim_idx"]
            snow_w = np.where(z[ri] > 0.4, 0.68, np.where(z[ri] > -0.3, 0.42, 0.16)).astype(np.float32)
            # In the last 8 beats, snow-light dims so the bead stands alone on the dark rim
            snow_dim = 0.35 if s.togo < 8.0 else 1.0
            ripple = 0.72 + 0.28 * np.sin(x[ri] * 3.0 + st["clock"] * 0.8) + 0.25 * st["bass"] * s.drive
            paint(rgb, c["snow"], snow_w * ripple * 0.55 * frost_k * snow_dim * w_dusk, ri)

        # Cooling copper ribs laid inside one another!
        # Zara's voice holds onto every one: vocal level slows cooling & boosts copper warmth!
        cool_rate = 14.0 if st["voice"] > 0.25 else 5.5
        st["rib_heat"] *= np.exp(-beats / cool_rate)
        # Current active day's arc warms up as the sun runs across it
        st["rib_heat"][day] = max(float(st["rib_heat"][day]), 0.68 + 0.32 * st["voice"])
        # Earlier longer arcs remain faintly cooling behind/outside when not in final bead countdown
        if s.togo > 10.0:
            for k in range(day):
                st["rib_heat"][k] = max(float(st["rib_heat"][k]), (0.28 + 0.28 * st["voice"]) * (0.78 ** (day - k)))

        # Draw nested cooling copper ribs (skipping outer ribs once we're down to the tiny bead!)
        width = 0.105 * autumn_k
        for k in range(5):
            heat = float(st["rib_heat"][k])
            if heat < 0.04 or (s.togo < 7.0 and k < 4):
                continue
            idx, dist, u, dw = st["ribs"][k]
            band = np.clip((width - dist) / max(width, 0.02), 0.0, 1.0)
            # Active day has the tangerine sun gliding along its arc!
            if k == day and day < 5:
                sun_d = np.abs(u - st["sun_u"])
                sun_orb = np.clip((0.14 - sun_d) * 10.0, 0.0, 1.0)
                # Trail behind the sun cools from tangerine to burnt copper
                trail = np.clip(1.0 - np.maximum(0.0, st["sun_u"] - u) * 1.4, 0.25, 1.0) * (u <= st["sun_u"] + 0.08)
                paint(rgb, c["copper"], band * (0.35 + 0.65 * trail) * heat * dw * w_dusk, idx)
                blend(rgb, c["sun"], np.clip(band * sun_orb * 1.15 * dw * w_dusk, 0.0, 1.0), idx)
                blend(rgb, c["bead"], np.clip(band * np.clip((0.06 - sun_d) * 20.0, 0.0, 1.0) * dw * w_dusk, 0.0, 1.0), idx)
            else:
                # Cooling copper rib held alive by the voice!
                glow = heat * (0.58 + 0.42 * st["voice"] + 0.22 * k_punch * s.drive)
                paint(rgb, c["copper"], band * glow * dw * w_dusk, idx)

        # Day 5 (or final countdown): just a bright tangerine bead on the rim, up and down in a beat!
        if day >= 5 or s.togo < 12.0:
            fr = st["front_rim"]
            bob = 0.5 + 0.5 * np.cos(2.0 * np.pi * (st["clock"] % 1.0))
            bead_w = 0.14 + 0.14 * bob + 0.10 * st["voice"]
            bead_m = np.clip((bead_w - np.abs(x[fr])) * 12.0, 0.0, 1.0)
            blend(rgb, c["sun"], np.clip(bead_m * (0.85 + 0.35 * bob) * dusk * alive, 0.0, 1.0), fr)
            blend(rgb, c["bead"], np.clip(np.clip((0.09 - np.abs(x[fr])) * 18.0, 0.0, 1.0) * (0.7 + 0.4 * bob) * dusk * alive, 0.0, 1.0), fr)

        # When drums roll in Up 1 (before final countdown), keep kicks & bass moving visibly on front posts
        if s.drive > 0.42 and s.togo > 10.0:
            fp = st["front_posts"]
            if st["kick"] < 0.7:
                ky = -0.9 + 2.4 * st["kick"]
                kr = np.clip((0.15 - np.abs(y[fp] - ky)) * 12.0, 0.0, 1.0) * (1.0 - st["kick"] / 0.7)
                paint(rgb, c["sun"], kr * 0.75 * s.drive * w_dusk, fp)
            if frost_k > 0.05 and st["bass"] > 0.25:
                paint(rgb, c["snow"], np.full(len(fp), 0.28 * st["bass"] * s.drive * frost_k * w_dusk, np.float32), fp)

    # =========================================================================
    # MODE 2: THE DROP — POLAR NIGHT! RIM STAYS DARK, ALL OLD ARCS BLAZE OVERHEAD,
    #         THEN GO OUT FROM THE LONGEST IN!
    # =========================================================================
    if polar > 0.02:
        act = s.scene % 4
        second = s.drops >= 2
        w_pol = polar * alive

        # Advance the "going out from longest in" cycle every 16 beats (8 beats on Drop 2+)
        cycle_len = 12.0 if second else 16.0
        st["peel"] = (st["peel"] + beats * way) % cycle_len
        # First 3.5 beats of every drop: ALL 6 ribs stay blazing overhead together!
        if s.since < 3.5:
            peel_n = -0.5
        else:
            # Progressively extinguish ribs 0 -> 1 -> 2 -> 3 -> 4, then re-ignite on the new cycle!
            peel_n = (st["peel"] / cycle_len) * 5.8 - 0.6

        if night_hold:
            peel_n = 5.5  # plunges into deep polar night blue with icy snow crystals!

        # 1. Deep Arctic Blue Snow-Light & Aurora rolling in on the sub-bass (0.68 sub!)
        #    Notice: the bottom front rim (y < -0.82) STAYS DARK ("the rim stays dark")!
        if frost_k > 0.02:
            fp = st["front_posts"]
            ft = st["front_top"]
            # Polar blue snow-light washes down from the outer crown as outer warm arcs go out
            aurora_wave = 0.55 + 0.45 * np.sin(y[fp] * 3.8 - st["clock"] * 1.8)
            frost_level = (0.42 + 0.58 * st["bass"] + (0.45 if night_hold else 0.0)) * frost_k * w_pol
            # Keep very bottom of posts dark so the rim stays unmistakably dark!
            above_rim = np.clip((y[fp] + 0.80) * 5.0, 0.0, 1.0)
            paint(rgb, c["snow"], aurora_wave * above_rim * frost_level * 0.78, fp)

            if act in (1, 3) or night_hold:
                # Sweeping arctic aurora ribbon across the front top rail!
                top_wave = 0.5 + 0.5 * np.sin(x[ft] * 3.2 + st["clock"] * (2.6 if second else 1.8))
                paint(rgb, c["snow"], top_wave * frost_level * 0.85, ft)
                if night_hold or s_punch > 0.25:
                    spark = (st["at"].grain[ft] > 0.62).astype(np.float32) * (0.45 + 0.55 * s_punch)
                    paint(rgb, c["ice"], spark * frost_level, ft)

        # 2. ALL SIX OLD AUTUMN ARCS OVERHEAD — blazing tangerine & copper, extinguishing longest-in!
        width = (0.155 + 0.045 * k_punch) * autumn_k
        st["twin"] = (st["twin"] + beats * (0.38 if second else 0.28) * way) % 1.0
        for k in range(5):
            if act == 3 and s.since >= 3.5 and not night_hold:
                wave_pos = 2.0 + 2.2 * np.sin(st["clock"] * np.pi / 4.0)
                lit_k = float(np.clip(1.35 - 0.55 * abs(k - wave_pos), 0.15, 1.0))
            else:
                lit_k = float(np.clip(1.0 - (peel_n - k) * 1.15, 0.0, 1.0))

            heat = max(lit_k, float(st["rib_heat"][k]) * 0.65)
            st["rib_heat"][k] *= np.exp(-beats / 2.2)
            if heat < 0.04:
                continue

            idx, dist, u, dw = st["ribs"][k]
            not_rim = (y[idx] > -0.82).astype(np.float32)
            band = np.clip((width - dist) / max(width, 0.02), 0.0, 1.0) * not_rim

            warmth = float(np.clip(heat * (0.55 + 0.45 * k_punch + 0.30 * st["vocal_flare"]), 0.0, 1.0))
            rib_col = c["copper"] * (1.0 - warmth) + c["sun"] * warmth
            power = (0.86 + 0.32 * k_punch + 0.22 * st["voice"]) * heat * dw * w_pol
            blend(rgb, rib_col, np.clip(band * power, 0.0, 0.96), idx)

            if act == 2:
                su = st["twin"] if k % 2 == 0 else (1.0 - st["twin"])
                orb = np.clip((0.14 - np.abs(u - su)) * 10.0, 0.0, 1.0)
                blend(rgb, c["bead"], np.clip(band * orb * 1.05 * dw * w_pol, 0.0, 1.0), idx)

        # 3. Snare polar-ice crystal flash on the top corners (crisp icy blue accent!)
        if s_punch > 0.10 and frost_k > 0.05:
            tc = st["top_corners"]
            tc_w = np.where(z[tc] > 0.0, 1.0, 0.55).astype(np.float32)
            blend(rgb, c["ice"], np.clip(tc_w * s_punch * 0.88 * frost_k * w_pol, 0.0, 1.0), tc)

        # 4. Hero vocal: tight molten-gold crest travelling along the front top rail (stays saturated!)
        if st["voice"] > 0.16 or st["vocal_flare"] > 0.16:
            v_pow = max(st["voice"], st["vocal_flare"]) * w_pol * s.hero_light
            ft = st["front_top"]
            vx = (h.pitch * 1.4 - 0.7)
            crest = np.clip((0.36 - np.abs(x[ft] - vx)) * 6.0, 0.0, 1.0)
            blend(rgb, c["bead"], np.clip(crest * v_pow * 0.85, 0.0, 0.9), ft)

        # Enforce "the rim stays dark" cleanly across the front bottom rail in the drop!
        fr = st["front_rim"]
        rgb[fr] *= (1.0 - 0.94 * polar)

    rgb *= s.light
    # Keep the lone rim bead shining ONLY in the final bead phase (not during early high arcs!)
    if st["vocal_flare"] > 0.2 and dusk > 0.3 and (st["day"] >= 5 or s.togo < 12.0):
        fr = st["front_rim"]
        bead = np.clip((0.14 - np.abs(x[fr])) * 14.0, 0.0, 1.0)
        blend(rgb, c["bead"], bead * st["vocal_flare"] * alive * s.hero_light, fr)
