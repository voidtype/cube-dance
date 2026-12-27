"""A vampire squid on the pull in pitch-black abyssal water. A velvety maroon umbrella hangs high on the
front of the cube with one round sky-blue eye open at the crown and two photophore dots at its shoulders
that blink out in a cheeky wink. On every disco stab the webbed maroon arms spread wide and theatrical
down the front posts, then pull tight and quiet into the dark water before the drop.

At the drop the cape turns inside out over its own head into a spiky black-and-crimson pineapple crown,
and out of the arm tips pours a swirling cloud of hot electric-blue bioluminescent sparks that vortex
around the cube. In later scenes the squid slips back into the dark, leaving the hot blue spark cloud
dancing across the frame long after it has left the party."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Disco Party Baby - Original Mix",
    "artist": "Vampire Sex",
    "bpm": 127.0,
    "seconds": 189,
}
SWATCHES = {
    "velvet": "#9e0632",
    "spine": "#eb1458",
    "eye": "#38c8ff",
    "spark": "#006eff",
    "glint": "#8ceeff",
}
KNOBS = {
    "sparks": Knob(1.0, 0.2, 1.8),
    "flair": Knob(1.0, 0.3, 1.6),
}
PADS = {
    "ink": Pad("fire", "spark"),
    "pineapple": Pad("toggle", "spine"),
}
TAU = 2.0 * np.pi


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

    front_top = np.flatnonzero(cube.rails & (y > 0.78) & (z > 0.72))
    front_bot = np.flatnonzero(cube.rails & (y < -0.78) & (z > 0.72))
    front_posts = np.flatnonzero(cube.posts & (z > 0.55))
    side_top = np.flatnonzero(cube.rails & (y > 0.78) & (np.abs(x) > 0.72))
    posts = np.flatnonzero(cube.posts)
    top_front_corners = np.flatnonzero(cube.corners & (y > 0.5) & (z > 0.5))

    # One round sky-blue eye dead centre on the front top rail
    eye_idx = front_top[np.abs(x[front_top]) < 0.20]
    eye_shape = np.clip((0.17 - np.abs(x[eye_idx])) * 12.0, 0.0, 1.0).astype(np.float32)

    # Two glowing photophore dots at the squid's shoulders (upper left & right front posts)
    sh_l = front_posts[(x[front_posts] < 0.0) & (np.abs(y[front_posts] - 0.60) < 0.14)]
    sh_r = front_posts[(x[front_posts] > 0.0) & (np.abs(y[front_posts] - 0.60) < 0.14)]
    sh_l_w = np.clip((0.12 - np.abs(y[sh_l] - 0.60)) * 16.0, 0.0, 1.0).astype(np.float32)
    sh_r_w = np.clip((0.12 - np.abs(y[sh_r] - 0.60)) * 16.0, 0.0, 1.0).astype(np.float32)

    # Precomputed vortex coordinates for the swirling hot-blue bioluminescent spark cloud
    theta = np.arctan2(z, x).astype(np.float32)
    # Deterministic spark-cell phases so the cloud looks like crisp dancing sparks, not a wash
    spark_phase = (at.grain * TAU + x * 7.3 + y * 9.1 + z * 6.7).astype(np.float32)
    depth_spark = np.where(z > 0.35, 1.0, np.where(z > -0.35, 0.68, 0.42)).astype(np.float32)

    # Spiky pineapple crown mask: sharp alternating black gaps & crimson spines along upper front & top
    crown_idx = np.flatnonzero((y > 0.18) & ((z > 0.45) | ((y > 0.78) & (z > -0.25))))
    # High-contrast alternating spikes: ~50% sharp spines, ~50% pure black gaps!
    crown_coord = np.where(np.abs(y[crown_idx]) > 0.78, x[crown_idx] * 4.5, y[crown_idx] * 5.2)
    crown_spikes = (np.abs((crown_coord + 0.5) % 1.0 - 0.5) < 0.24).astype(np.float32)

    return {
        "hero": Hero("stab", 300, 620),
        "score": Score(),
        "at": at,
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "front_top": front_top,
        "front_bot": front_bot,
        "front_posts": front_posts,
        "side_top": side_top,
        "posts": posts,
        "top_front_corners": top_front_corners,
        "eye_idx": eye_idx,
        "eye_shape": eye_shape,
        "sh_l": sh_l,
        "sh_r": sh_r,
        "sh_l_w": sh_l_w,
        "sh_r_w": sh_r_w,
        "theta": theta,
        "spark_phase": spark_phase,
        "depth_spark": depth_spark,
        "crown_idx": crown_idx,
        "crown_spikes": crown_spikes,
        "clock": 0.0,
        "invert": 0.0,
        "spread": 0.0,
        "wink_t": 9.0,
        "wink_side": 0,
        "kick": 9.0,
        "snare": 9.0,
        "bass": 0.0,
        "cloud": 0.0,
        "swirl": 0.0,
        "ink_cd": 9.0,
        "bursts": [],
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st["bursts"].clear()
        st.update(invert=0.0, spread=0.0, wink_t=9.0, kick=9.0, snare=9.0, bass=0.0, cloud=0.0, swirl=0.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    sparks_k = f.knob["sparks"]
    flair_k = f.knob["flair"]
    st["clock"] += beats * way
    alive = min(1.0, 0.16 + 3.2 * f.energy)

    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snare"] = 0.0 if ear.snap else st["snare"] + beats
    st["ink_cd"] += beats
    st["wink_t"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))

    # Cheeky wink on alternate snares or every 4 beats
    if (ear.snap and st["wink_t"] > 1.8) or st["wink_t"] > 4.2:
        st["wink_t"] = 0.0
        st["wink_side"] = 1 - st["wink_side"]

    # Main drop mode: inverted pineapple + swirling cloud of hot blue sparks!
    # After the main drop (or in the outro), let the hot blue sparks linger and dance
    # even after the squid has slipped away into the dark!
    raging = (s.storm > 0.36 and s.calm < 7.0 and s.drops > 0) or (s.since < 28 and s.drops > 0)
    approaching = (s.togo < 24.0 and s.since > 20.0)
    outro = bool(f.track and f.track.phrase and f.track.phrase.kind == "outro")
    after_party = (outro or (s.drops >= 2 and s.since > 40.0)) and (not approaching) and (not raging) and (s.drive > 0.20)
    want_invert = 0.0 if approaching else (1.0 if (raging or after_party) else 0.0)
    if f.pad["pineapple"].active:
        want_invert = 1.0 - want_invert

    if s.drop:
        st["invert"] = 1.0
        st["cloud"] = 1.25
        st["bursts"] = st["bursts"][-2:] + [[0.0, 1.35]]

    st["invert"] += (want_invert - st["invert"]) * (
        1.0 - np.exp(-beats / (0.16 if want_invert > st["invert"] else 1.2))
    )

    # Disco stabs spread the webbed maroon arms wide & theatrical, or fire blue spark bursts in drop!
    if h.note:
        st["spread"] = 1.0
        if st["invert"] > 0.45 and sparks_k > 0.05:
            st["cloud"] = min(1.35, st["cloud"] + 0.45)
            if st["ink_cd"] > 0.4:
                st["ink_cd"] = 0.0
                st["bursts"] = st["bursts"][-2:] + [[0.0, 0.95]]
    st["spread"] = max(st["spread"] * np.exp(-beats / 0.85), 0.55 * h.level)

    if f.pad["ink"].pressed and st["ink_cd"] > 0.4:
        st["ink_cd"] = 0.0
        st["cloud"] = min(1.35, st["cloud"] + 0.85)
        st["bursts"] = st["bursts"][-2:] + [[0.0, 1.2]]

    if ear.snap and s.drive > 0.35 and st["invert"] > 0.45:
        st["cloud"] = min(1.25, st["cloud"] + 0.30)

    k_punch = float(np.exp(-st["kick"] / 0.28))
    s_punch = float(np.exp(-st["snare"] / 0.30))
    inv = st["invert"]
    pull = 1.0 - inv
    x, y, z = st["x"], st["y"], st["z"]

    # =========================================================================
    # MODE 1: VAMPIRE SQUID ON THE PULL (hanging velvety maroon umbrella,
    #         one round sky-blue eye, winking shoulder dots, theatrical webbed arms!)
    # =========================================================================
    if pull > 0.02:
        # Hold build tight & quiet in the 15s Up 3 breakdown (s.togo < 26 beats) so drop pops huge!
        tuck = 1.0
        build_dim = 1.0
        if s.togo < 26.0:
            tuck = float(np.clip(s.togo / 26.0, 0.12, 1.0))
            build_dim = float(np.clip(0.32 + 0.68 * (s.togo / 22.0), 0.28, 1.0))
        w_pull = pull * alive * build_dim

        # Umbrella crown spans along the front top rail (compact in build, wide on disco stabs!)
        spread_amt = (0.38 + 0.58 * st["spread"] * tuck + 0.22 * k_punch * s.drive * tuck) * flair_k
        ft = st["front_top"]
        crown_w = np.clip((spread_amt - np.abs(x[ft])) * 6.5, 0.0, 1.0)
        # Velvety breathing pulse on the umbrella dome
        velvet_pulse = 0.62 + 0.28 * st["bass"] * s.drive + 0.22 * np.sin(st["clock"] * 1.4)
        paint(rgb, c["velvet"], crown_w * velvet_pulse * w_pull, ft)

        # Theatrical webbed arms hanging down the two front posts (spread far down on disco stabs & kicks!)
        fp = st["front_posts"]
        arm_reach = (0.48 + 1.15 * st["spread"] * tuck + 0.45 * k_punch * s.drive * tuck) * flair_k
        arm_bot = 1.0 - min(1.85, arm_reach)
        # Webbing texture: scalloped ripples along the outstretched arms
        web = 0.52 + 0.48 * np.sin(y[fp] * 13.0 - st["clock"] * 3.2)
        in_arm = np.clip((y[fp] - arm_bot) * 7.0, 0.0, 1.0)
        # Brighter theatrical ruby-maroon web edge near the spreading arm tips!
        tip_rim = np.clip((0.24 - np.abs(y[fp] - arm_bot)) * 8.0, 0.0, 1.0) * (0.45 + 0.55 * st["spread"])
        paint(rgb, c["velvet"], in_arm * web * (0.62 + 0.30 * st["bass"]) * w_pull, fp)
        paint(rgb, c["spine"], tip_rim * (0.85 + 0.35 * st["spread"]) * w_pull, fp)

        # On big stabs during the groovy verse (not tucked in build), arms also flare onto front top corners & side rails!
        if st["spread"] > 0.30 and tuck > 0.45 and s.drive > 0.35:
            tfc = st["top_front_corners"]
            paint(rgb, c["spine"], np.full(len(tfc), 0.72 * st["spread"] * tuck * w_pull, np.float32), tfc)
            st_r = st["side_top"]
            side_flare = np.clip((z[st_r] - (0.35 - 0.55 * st["spread"])) * 4.0, 0.0, 1.0)
            paint(rgb, c["velvet"], side_flare * 0.55 * st["spread"] * tuck * w_pull, st_r)

        # Chunky house bassline throb along bottom front corners when grooving outside build!
        if s.drive > 0.45 and tuck > 0.50 and st["bass"] > 0.25:
            fb = st["front_bot"]
            # Two subtle deep-water bass ripples echoing under the hanging arms
            b_wave = np.clip((0.45 * st["bass"] - np.abs(np.abs(x[fb]) - 0.65)) * 7.0, 0.0, 1.0)
            paint(rgb, c["velvet"], b_wave * 0.58 * s.drive * w_pull, fb)

        # --- ONE ROUND SKY-BLUE EYE (always staring calmly from the dark front crown!) ---
        eye_b = (0.88 + 0.25 * st["spread"]) * pull * alive * max(build_dim, 0.55)
        blend(rgb, c["eye"], np.clip(st["eye_shape"] * eye_b, 0.0, 1.0), st["eye_idx"])
        # Crisp bright glint right in the centre of the eye
        eye_core = np.clip((0.06 - np.abs(x[st["eye_idx"]])) * 24.0, 0.0, 1.0)
        blend(rgb, c["glint"], eye_core * 0.75 * eye_b, st["eye_idx"])

        # --- TWO GLOWING SHOULDER PHOTOPHORE DOTS THAT GO OUT LIKE A WINK! ---
        # Wink dips one shoulder dot cleanly to 0 for ~0.55 beats while the other glows steady!
        wink_dip = 1.0 - float(np.clip(1.0 - abs(st["wink_t"] - 0.35) / 0.30, 0.0, 1.0))
        l_on = wink_dip if st["wink_side"] == 0 else 1.0
        r_on = wink_dip if st["wink_side"] == 1 else 1.0
        dot_b = 0.92 * pull * alive * max(build_dim, 0.48)
        blend(rgb, c["eye"], st["sh_l_w"] * l_on * dot_b, st["sh_l"])
        blend(rgb, c["eye"], st["sh_r_w"] * r_on * dot_b, st["sh_r"])
        blend(rgb, c["glint"], st["sh_l_w"] * l_on * 0.55 * dot_b, st["sh_l"])
        blend(rgb, c["glint"], st["sh_r_w"] * r_on * 0.55 * dot_b, st["sh_r"])

    # =========================================================================
    # MODE 2: THE DROP — INVERTED SPIKY BLACK PINEAPPLE + SWIRLING HOT BLUE SPARKS!
    # =========================================================================
    if inv > 0.02:
        act = s.scene % 4
        w_inv = inv * alive

        # Scene 2 or Outro after-party ("long after it has left the party"): the squid glides away
        # into the dark, leaving ONLY the dazzling swirling cloud of hot blue sparks dancing!
        squid_present = 0.0 if after_party else (0.12 if (act == 2 and s.since > 16.0) else 1.0)

        # 1. SPIKY BLACK PINEAPPLE CROWN (turned inside out over its head!)
        if squid_present > 0.05:
            ci = st["crown_idx"]
            # Sharp black gaps between glowing crimson-maroon spines; pulses outward on kicks!
            spiky_h = 0.24 - 0.18 * k_punch * flair_k
            in_pineapple = (y[ci] > spiky_h).astype(np.float32)
            # In Scene 3 ("Encore Pull"), arms flare even wider down the front posts!
            if act == 3:
                in_pineapple = np.maximum(in_pineapple, (y[ci] > -0.15).astype(np.float32) * 0.75)
            spine_m = st["crown_spikes"] * in_pineapple * squid_present * flair_k
            # Velvet base + bright crimson spine tips (leaving black gaps pure dark!)
            pine_b = (0.82 + 0.42 * k_punch + 0.25 * st["bass"]) * w_inv
            blend(rgb, c["velvet"], np.clip(spine_m * 0.85 * pine_b, 0.0, 1.0), ci)
            # Hot ruby tips at the spiky ends
            tip_mask = spine_m * (np.abs(y[ci] - 0.58) < 0.26)
            blend(rgb, c["spine"], np.clip(tip_mask * 0.95 * pine_b, 0.0, 1.0), ci)
            # Front top corners lock as spiky pineapple horns on kicks!
            tfc = st["top_front_corners"]
            blend(rgb, c["spine"], np.full(len(tfc), min(1.0, (0.55 + 0.45 * k_punch) * squid_present * w_inv), np.float32), tfc)

            # One sky-blue eye peeks slyly from inside the spiky crown!
            blend(rgb, c["eye"], np.clip(st["eye_shape"] * 0.95 * squid_present * w_inv, 0.0, 1.0), st["eye_idx"])

        # 2. SWIRLING CLOUD OF HOT BLUE BIOLS SPARKS POURING FROM THE ARM TIPS!
        #    Dances & swirls in a 3D helical vortex around the cube long after the squid leaves!
        st["cloud"] = max(0.72 if inv > 0.5 else 0.0, st["cloud"] * np.exp(-beats / 3.5))
        # Alternate vortex swirl direction every 8 beats in Scene 1 for hypnotic disco groove!
        swirl_dir = -way if (act == 1 and (int(st["clock"]) // 8) % 2 == 1) else way
        swirl_speed = (1.15 if act != 1 else 1.75) * (1.0 + 0.65 * st["bass"])
        st["swirl"] = (st["swirl"] + beats * swirl_speed * swirl_dir) % (10.0 * TAU)

        # Fast vectorized helical spark ribbons: only evaluate sparkle trig on active ribbon LEDs!
        th = st["theta"]
        sw = st["swirl"]
        helix1 = np.cos(2.0 * th + 2.4 * y - sw)
        helix2 = np.cos(3.0 * th - 1.9 * y + sw * 0.72)
        ribbon = np.clip((np.maximum(helix1, helix2 * 0.88) - 0.32) * 2.0, 0.0, 1.0)
        nz = np.flatnonzero(ribbon > 0.02)
        if nz.size:
            twinkle = np.sin(st["spark_phase"][nz] * 2.3 + sw * 3.1 + y[nz] * 5.0)
            density = (0.08 if (act == 2 or after_party) else 0.24) - 0.14 * min(1.0, st["spread"]) - 0.10 * k_punch
            dots = np.clip((twinkle - density) * 3.8, 0.0, 1.0)
            hot_cores = np.clip((twinkle - (density + 0.58)) * 9.0, 0.0, 1.0)

            cloud_pow = (0.82 + 0.40 * st["bass"] + 0.35 * k_punch + 0.25 * s_punch) * min(1.2, st["cloud"]) * sparks_k * w_inv
            base_w = ribbon[nz] * st["depth_spark"][nz] * cloud_pow
            paint(rgb, c["spark"], base_w * dots, nz)
            paint(rgb, c["glint"], base_w * hot_cores * 0.68, nz)

        # Bottom front rail catches swirling blue bioluminescent wake dancing along the floor!
        fb = st["front_bot"]
        wake = np.clip(np.sin(x[fb] * 5.2 - sw * 1.6) * 0.7 + 0.45 * st["bass"], 0.0, 1.0)
        w_sin = np.sin(st["spark_phase"][fb] * 2.0 - sw * 2.8)
        paint(rgb, c["spark"], wake * (w_sin > 0.12).astype(np.float32) * (0.85 + 0.45 * k_punch) * sparks_k * w_inv, fb)
        paint(rgb, c["glint"], wake * (w_sin > 0.78).astype(np.float32) * 0.62 * sparks_k * w_inv, fb)

    # =========================================================================
    # FRESH SPARK BURSTS POURING OUT OF THE ARM TIPS (drop, disco stabs, 'ink' pad!)
    # =========================================================================
    if st["bursts"] and sparks_k > 0.05:
        for b in st["bursts"]:
            b[0] += beats * 2.1
            age, strength = b
            if age > 2.4:
                continue
            fade = float(np.clip(1.0 - age / 2.4, 0.0, 1.0)) * strength * sparks_k * alive
            # Pour downward from the upper arm tips (y = +0.85) down the posts and out across the floor!
            drop_y = 0.90 - 1.15 * age
            shell = np.clip((0.30 - np.abs(y - drop_y)) * 6.5, 0.0, 1.0)
            bnz = np.flatnonzero(shell > 0.02)
            if bnz.size:
                bsin = np.sin(st["spark_phase"][bnz] * 3.1 + age * 9.0)
                bw = shell[bnz] * fade * st["depth_spark"][bnz]
                paint(rgb, c["spark"], bw * (bsin > 0.15).astype(np.float32) * 1.15, bnz)
                paint(rgb, c["glint"], bw * (bsin > 0.78).astype(np.float32) * 0.68, bnz)
        st["bursts"] = [b for b in st["bursts"] if b[0] < 2.4]

    rgb *= s.light
    # Keep the lone sky-blue eye gleaming softly right up to the drop via hero_light!
    if pull > 0.3:
        blend(rgb, c["eye"], st["eye_shape"] * 0.65 * pull * alive * s.hero_light, st["eye_idx"])
