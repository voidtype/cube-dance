"""A ship laying telegraph cable across an ocean: a small tar-black hull cutout with one warm amber lantern
creeps along the crowd-facing top edges over dark atlantic swells, paying a copper cable down the nearest
front post and out across the seabed behind it. Through the build the cable grows longer and longer as the
ocean dims. At the drop, the first signal fires — a blazing electric-gold telegraph blip races back the
entire length of the copper line home, waking two-way Morse traffic, relay bursts, and deep-sea sonar waves."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "How Far", "artist": "TEED", "bpm": 128.0, "seconds": 361}
SWATCHES = {
    "sea": "#00587a",
    "foam": "#18d4c4",
    "lantern": "#ffaa32",
    "copper": "#c85c24",
    "signal": "#ffea38",
}
KNOBS = {
    "cable": Knob(1.0, 0.2, 1.8),
    "swell": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "morse": Pad("fire", "signal"),
    "lantern": Pad("hold", "lantern"),
}


def add(rgb, col, mask, where=None):
    if np.ndim(mask) == 0:
        v = float(mask)
        if v > 0.008:
            if where is None:
                rgb += col * v
            else:
                rgb[where] += col * v
        return
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        rgb[idx] += mask[lit, None].astype(np.float32) * col


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), axis=1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Even perimeter coordinate 0..1 starting at front-left corner (-1, +1) -> across front -> right -> back -> left
    big = np.maximum(np.abs(x), np.abs(z)) + 1e-6
    ax, az = x / big, z / big
    perim = np.where(
        az >= np.abs(ax), 1.0 + ax,
        np.where(ax >= np.abs(az), 3.0 - az,
                 np.where(az <= -np.abs(ax), 5.0 - ax, 7.0 + az))
    ) / 8.0
    # 0.0 = front-left corner, 0.25 = front-right, 0.50 = back-right, 0.75 = back-left
    perim = (perim % 1.0).astype(np.float32)

    front = z > 0.65
    top_ring = np.flatnonzero((y > 0.88) & ~at.post)
    bot_ring = np.flatnonzero((y < -0.88) & ~at.post)
    all_posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    front_top = np.flatnonzero((y > 0.88) & (z > 0.85))
    front_bot = np.flatnonzero((y < -0.88) & (z > 0.85))
    diag = np.flatnonzero(cube.diagonals)
    # Shore station at bottom-left-front corner
    shore_d = np.linalg.norm(p - np.array([-1.0, -1.0, 1.0], np.float32), axis=1).astype(np.float32)
    shore = np.flatnonzero(shore_d < 0.45)

    # Identify the 4 posts by corner index around perim: 0:FL(0.0), 1:FR(0.25), 2:BR(0.50), 3:BL(0.75)
    post_corner = np.zeros(all_posts.size, int)
    px, pz = x[all_posts], z[all_posts]
    post_corner[(px < 0) & (pz > 0)] = 0
    post_corner[(px > 0) & (pz > 0)] = 1
    post_corner[(px > 0) & (pz < 0)] = 2
    post_corner[(px < 0) & (pz < 0)] = 3
    post_y01 = np.clip((y[all_posts] + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)

    # Thin single-strip mask on posts & bottom ring for the taut copper wire
    out_r = np.abs(x) + np.abs(z)
    thin_post = out_r[all_posts] > (out_r[all_posts].max() - 0.14)
    rails = np.flatnonzero(np.abs(y) > 0.86)
    rails_perim = perim[rails].copy()
    rails_w = np.where(z[rails] > 0.5, np.float32(1.05), np.float32(0.52))
    br_idx_in_all = np.zeros(cube.n, bool)
    br_idx_in_all[bot_ring] = True

    return {
        "hero": Hero("voice", 320, 950),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "perim": perim,
        "front": front,
        "top_ring": top_ring,
        "tr_perim": perim[top_ring].copy(),
        "tr_front": (z[top_ring] > 0.5).copy(),
        "bot_ring": bot_ring,
        "br_perim": perim[bot_ring].copy(),
        "br_front": (z[bot_ring] > 0.5).copy(),
        "rails": rails,
        "rails_perim": rails_perim,
        "rails_w": rails_w,
        "all_posts": all_posts,
        "post_corner": post_corner,
        "post_y01": post_y01,
        "thin_post": thin_post,
        "ap_front": (z[all_posts] > 0.5).copy(),
        "front_posts": front_posts,
        "front_top": front_top,
        "front_bot": front_bot,
        "diag": diag,
        "shore": shore,
        "shore_w": np.clip(1.0 - shore_d[shore] / 0.45, 0.0, 1.0).astype(np.float32),
        # Dynamic state
        "clock": 0.0,
        "beat_n": 0,
        "began": 0,
        "ship": 0.06,        # ship position 0..1 around top ring (starts near front-left)
        "paid": 0.18,        # length of copper cable paid out along seabed (grows to 1.0 in build)
        "blips": [],         # [cable_pos (1.0=ship -> 0.0=shore), speed, width, color_kind (0=gold, 1=foam)]
        "first_sig": 9.0,    # beats since drop first-signal launch
        "shore_flash": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "flare": 0.0,
        "note_pos": 0.0,
        "bass": 0.0,
        "wave_t": 0.0,
    }


def launch_blip(st, start=1.0, speed=0.45, width=0.075, kind=0):
    st["blips"] = st["blips"][-3:] + [[start, speed, width, kind]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    cable_k = f.knob["cable"]
    swell_k = f.knob["swell"]

    if f.discontinuity:
        st["blips"].clear()
        st.update(
            ship=0.06, paid=0.22, first_sig=9.0, shore_flash=0.0,
            kick=9.0, snap=9.0, flare=0.0, bass=0.0, wave_t=0.0
        )

    alive = min(1.0, 3.5 * f.energy)
    raging = s.storm > 0.5 and s.drops > 0
    near_drop = (not raging) and (s.togo < 10.0)
    build_hold = np.clip((s.togo - 1.0) / 9.0, 0.20, 1.0) if near_drop else 1.0

    st["clock"] += beats * way
    st["wave_t"] += beats * way * (0.85 if raging else 0.42)
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["first_sig"] += beats
    st["shore_flash"] *= np.exp(-beats / 1.4)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    if ear.beat:
        st["beat_n"] += 1

    # --- Advance the tar-black cable ship slowly along the top ring ---
    if not f.pad["lantern"].held:
        creep = (0.013 if raging else (0.0075 if near_drop else 0.0042)) * cable_k
        st["ship"] = (st["ship"] + beats * creep * way) % 1.0
    # Pay out more and more copper cable during the intro & build!
    if not raging:
        pay_rate = 0.012 if near_drop else (0.0055 * (0.4 + 0.6 * s.drive))
        st["paid"] = min(1.0, st["paid"] + beats * pay_rate * cable_k)
    else:
        st["paid"] = 1.0

    # --- Drop: THE FIRST SIGNAL! One blazing gold blip races back the entire way home! ---
    if s.drop:
        st["began"] = ear.beats
        st["first_sig"] = 0.0
        st["paid"] = 1.0
        st["blips"].clear()
        launch_blip(st, start=1.0, speed=0.52, width=0.14, kind=0)

    if f.pad["morse"].pressed:
        launch_blip(st, start=1.0, speed=0.55, width=0.12, kind=0)

    if h.note:
        st["flare"] = 1.0
        st["note_pos"] = -0.82 + 1.64 * h.pitch
        if raging and len(st["blips"]) < 4:
            # Vocal/lead taps send Morse dots/dashes along the cable
            launch_blip(st, start=1.0 if (st["beat_n"] % 2 == 0) else 0.0,
                        speed=0.46 if (st["beat_n"] % 2 == 0) else -0.46,
                        width=0.075, kind=0)
    st["flare"] *= np.exp(-beats / 0.55)

    # In the chorus, kicks launch rhythmic telegraph pulses along the full laid cable
    if raging and ear.kick and st["first_sig"] > 1.8:
        direction = 1 if ((ear.beats - st["began"]) // 8) % 2 == 0 else -1
        launch_blip(st, start=1.0 if direction > 0 else 0.0,
                    speed=0.42 * direction, width=0.085, kind=0 if direction > 0 else 1)

    # Advance active telegraph blips along the 1D cable [0.0=shore .. 0.72=seabed .. 1.0=ship stern]
    next_blips = []
    for b in st["blips"]:
        b[0] -= beats * b[1]
        if b[0] <= 0.0:
            st["shore_flash"] = 1.0
        elif b[0] <= 1.05:
            next_blips.append(b)
    st["blips"] = next_blips

    # =========================================================================
    # 1. DEEP ATLANTIC OCEAN SWELLS (Subtle in intro/build, surging in chorus)
    # =========================================================================
    pwr = alive * (min(1.0, 0.85 + 0.35 * s.storm) if raging else build_hold * (0.50 + 0.35 * s.drive))
    if swell_k > 0.02:
        # Surface water ripple along the top ring (darkened where the tar-black hull floats!)
        tr = st["top_ring"]
        surf = 0.5 + 0.5 * np.sin(st["tr_perim"] * 18.0 - st["wave_t"] * 2.2)
        surf_w = np.where(st["tr_front"], 1.05, 0.52 if raging else 0.20)
        add(rgb, c["sea"], (0.28 + 0.42 * surf) * surf_w * swell_k * pwr * (0.95 if raging else 0.65), tr)
        add(rgb, c["foam"], (surf > 0.76) * 0.42 * surf_w * swell_k * pwr * (0.95 if raging else 0.55), tr)

        # Deep abyssal swell rising on lower posts with TEED's huge sub-bass!
        ap = st["all_posts"]
        swell_h = (0.34 if not raging else 0.52) + 0.32 * st["bass"]
        under = np.clip((swell_h - st["post_y01"]) * 5.0, 0.0, 1.0)
        wave_mod = 0.55 + 0.45 * np.sin(st["post_y01"] * 7.0 - st["wave_t"] * 2.0 + st["post_corner"] * 1.4)
        ap_w = np.where(st["ap_front"], 1.0, 0.55 if raging else 0.20)
        add(rgb, c["sea"], under * wave_mod * ap_w * swell_k * pwr * (0.85 if raging else 0.50), ap)

    # =========================================================================
    # 2. THE COPPER TELEGRAPH CABLE (Paid out down the post & along the seabed)
    # =========================================================================
    # Nearest post to the ship carries the vertical drop-cable from top rail down to the floor!
    ship_u = st["ship"]
    drop_corner = int(np.floor(((ship_u + 0.125) % 1.0) * 4.0)) % 4

    # 2a. Seabed copper line along bot_ring (length = st["paid"], starting at shore 0.0 -> ship corner)
    br = st["bot_ring"]
    br_p = st["br_perim"]
    laid_mask = (br_p <= st["paid"] + 0.02).astype(np.float32)
    # Crisp copper sheen + subtle rhythmic current
    cu_pulse = 0.65 + 0.35 * np.sin(br_p * 24.0 + st["clock"] * 2.5)
    br_w = np.where(st["br_front"], 1.15, 0.72 if raging else 0.42)
    add(rgb, c["copper"], laid_mask * cu_pulse * br_w * cable_k * alive * (0.95 if raging else 0.80), br)

    # 2b. Vertical catenary copper cable dropping down the post behind the ship
    ap = st["all_posts"]
    is_drop_post = (st["post_corner"] == drop_corner)
    # Outside the drop, keep the vertical line razor-thin on the drop post (plus subtle twin relay lines in drop)
    wire = is_drop_post & (st["thin_post"] if not raging else np.ones(ap.size, bool))
    add(rgb, c["copper"], wire.astype(np.float32) * (0.85 + 0.25 * st["bass"]) * cable_k * alive, ap)

    # 2c. Shore station beacon (bottom-left-front corner)
    shore_glow = (0.35 + 0.95 * st["shore_flash"]) * alive
    add(rgb, c["signal"] if st["shore_flash"] > 0.25 else c["copper"], st["shore_w"] * shore_glow, st["shore"])

    # =========================================================================
    # 3. THE TAR-BLACK HULL & ONE WARM AMBER LANTERN (Top Ring)
    # =========================================================================
    tr = st["top_ring"]
    d_ship = np.abs(((st["tr_perim"] - ship_u + 0.5) % 1.0) - 0.5)
    # Cut a tar-black hull silhouette right out of the ocean surface glow!
    hull = np.clip(1.0 - d_ship / 0.068, 0.0, 1.0)
    rgb[tr] *= (1.0 - 0.92 * (d_ship < 0.055))[:, None]
    # Solitary warm amber oil lantern on the ship's bow (ahead of hull center)
    lantern_u = (ship_u + 0.032 * (1 if way >= 0 else -1)) % 1.0
    d_lan = np.abs(((st["tr_perim"] - lantern_u + 0.5) % 1.0) - 0.5)
    lan_w = 0.042 if f.pad["lantern"].held else 0.028
    lantern = np.clip(1.0 - d_lan / lan_w, 0.0, 1.0)
    lan_flick = 0.82 + 0.18 * np.sin(st["clock"] * 6.5) + (0.45 if f.pad["lantern"].held else 0.0)
    add(rgb, c["lantern"], lantern * lan_flick * alive * 1.30, tr)
    add(rgb, c["signal"], (lantern ** 2.5) * 0.65 * alive, tr)

    # =========================================================================
    # 4. CHORUS / DROP SCENES (Hypnotic Deep-House Telegraph & Ocean Architecture)
    # =========================================================================
    if raging:
        count = ear.beats - st["began"]
        block8 = (count // 8) % 2
        act = (s.scene + max(0, s.drops - 1)) % 4

        # First-signal drop impact (first 3 beats): electric gold ring explodes down the front face & seabed
        if st["first_sig"] < 3.0:
            ff = np.clip(1.0 - st["first_sig"] / 3.0, 0.0, 1.0)
            front_wave = 1.0 - 0.85 * st["first_sig"]
            ring = np.clip(1.0 - np.abs(st["y"] - front_wave) / 0.24, 0.0, 1.0)
            add(rgb, c["signal"], ring * ff * 1.25)
            add(rgb, c["foam"], np.clip(1.0 - np.abs(st["y"] + front_wave) / 0.18, 0.0, 1.0) * ff * 0.90)

        if act == 0:
            # Scene 0: Transatlantic Morse — crisp golden dot-dash trains on top & bottom rails + seafoam tide
            rl = st["rails"]
            morse = np.sin(st["rails_perim"] * 38.0 - st["clock"] * (3.2 if not block8 else -3.2))
            dashes = (morse > 0.52).astype(np.float32) * st["rails_w"]
            add(rgb, c["signal"], dashes * (0.55 + 0.45 * st["bass"]) * pwr, rl)
            # Seafoam crest climbing front posts on kick
            if st["kick"] < 0.72:
                kf = np.clip(1.0 - st["kick"] / 0.72, 0.0, 1.0)
                crest_y = 0.10 + 0.78 * (1.0 - kf)
                bar = np.clip(1.0 - np.abs(st["post_y01"] - crest_y) / 0.14, 0.0, 1.0)
                add(rgb, c["foam"], bar * kf * np.where(st["ap_front"], 1.10, 0.55) * pwr, ap)

        elif act == 1:
            # Scene 1: Abyssal Thermocline — fast plane-dot turning ocean slab in seafoam with gold cable sparks
            yaw = st["wave_t"] * (0.55 if not block8 else -0.55)
            pitch = 0.68 * np.sin(st["wave_t"] * 0.65)
            cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
            normal = np.array([sy * cp, sp, cy * cp], np.float32)
            d_plane = np.abs(st["xyz"] @ normal)
            half = np.float32(0.22 + 0.10 * st["bass"])
            thermo = np.clip(1.5 - 1.5 * np.abs(d_plane - half) / 0.10, 0.0, 1.0)
            add(rgb, c["foam"], thermo * pwr * 1.00 * swell_k)
            br_spark = thermo[br] * (0.75 + 0.45 * ear.thump)
            add(rgb, c["signal"], br_spark * pwr * 1.15, br)

        elif act == 2:
            # Scene 2: Duplex Telegraph — gold Europe->America on top, cyan America->Europe on bottom, crossing on posts
            ft = st["front_top"]
            fb = st["front_bot"]
            t_wave = ((st["x"][ft] * 2.4 - st["clock"] * 1.4) % 1.0) < 0.32
            b_wave = ((st["x"][fb] * 2.4 + st["clock"] * 1.4) % 1.0) < 0.32
            add(rgb, c["signal"], t_wave.astype(np.float32) * (0.70 + 0.35 * ear.thump) * pwr, ft)
            add(rgb, c["foam"], b_wave.astype(np.float32) * (0.70 + 0.35 * st["bass"]) * pwr, fb)
            # Relay pulses bounce up & down the front posts in sync with the sub-bass
            fp = st["front_posts"]
            relay = ((st["y"][fp] * 2.2 - (1 if not block8 else -1) * st["clock"] * 1.2) % 1.0) < 0.28
            add(rgb, c["signal"], relay.astype(np.float32) * pwr * 0.90, fp)

        else:
            # Scene 3: Deep Trench Sonar — rising concentric rings from seabed + sweeping ship searchlight
            sonar_y = (st["clock"] * 0.48) % 1.0
            ring_p = np.clip(1.0 - np.abs(st["post_y01"] - sonar_y) / 0.12, 0.0, 1.0)
            add(rgb, c["foam"], ring_p * np.where(st["ap_front"], 1.15, 0.60) * pwr * swell_k, ap)
            # Sweeping golden telegraph pulse across bottom seabed
            bed_sweep = np.clip(1.0 - np.abs(((st["br_perim"] - st["clock"] * 0.18 + 0.5) % 1.0) - 0.5) / 0.14, 0.0, 1.0)
            add(rgb, c["signal"], bed_sweep * pwr * 1.05, br)

        # Every chorus snare: telegraph relay switches snap gold on the front diagonal corner braces!
        if st["snap"] < 0.50:
            sf = np.clip(1.0 - st["snap"] / 0.50, 0.0, 1.0)
            dg = st["diag"]
            sel = (st["z"][dg] > 0.0) if (st["beat_n"] % 2 == 0) else (st["y"][dg] < 0.0)
            add(rgb, c["signal"], sel * sf * pwr * 1.05, dg)

    # =========================================================================
    # 5. ACTIVE TELEGRAPH SIGNAL BLIPS RACING BACK ALONG THE ENTIRE CABLE!
    # =========================================================================
    if st["blips"]:
        ap_gold = np.zeros(ap.size, np.float32)
        ap_foam = np.zeros(ap.size, np.float32)
        br_gold = np.zeros(br.size, np.float32)
        br_foam = np.zeros(br.size, np.float32)
        on_p = (st["post_corner"] == drop_corner)
        for b_pos, b_spd, b_wid, b_kind in st["blips"]:
            if b_pos >= 0.72:
                y_at = np.clip((b_pos - 0.75) / 0.25, 0.0, 1.0)
                blip_p = on_p * np.clip(1.0 - np.abs(st["post_y01"] - y_at) / (b_wid * 2.4), 0.0, 1.0)
                if b_kind == 0:
                    np.maximum(ap_gold, blip_p, out=ap_gold)
                else:
                    np.maximum(ap_foam, blip_p, out=ap_foam)
            if b_pos <= 0.80:
                u_at = np.clip(b_pos / 0.75, 0.0, 1.0) * st["paid"]
                d_b = np.abs(st["br_perim"] - u_at)
                blip_b = np.clip(1.0 - d_b / b_wid, 0.0, 1.0)
                trail_d = (st["br_perim"] - u_at) * (1.0 if b_spd > 0 else -1.0)
                trail = np.clip(1.0 - trail_d / (b_wid * 2.5), 0.0, 1.0) * (trail_d > 0.0) * 0.50
                m_b = np.maximum(blip_b, trail)
                if b_kind == 0:
                    np.maximum(br_gold, m_b, out=br_gold)
                else:
                    np.maximum(br_foam, m_b, out=br_foam)
        ap_cut = np.maximum(ap_gold, ap_foam)
        if ap_cut.max() > 0.01:
            rgb[ap] *= (1.0 - 0.70 * ap_cut)[:, None]
            add(rgb, c["signal"], ap_gold * 1.35 * alive, ap)
            add(rgb, c["foam"], ap_foam * 1.35 * alive, ap)
        br_cut = np.maximum(br_gold, br_foam)
        if br_cut.max() > 0.01:
            rgb[br] *= (1.0 - 0.65 * br_cut)[:, None]
            add(rgb, c["signal"], br_gold * 1.35 * alive, br)
            add(rgb, c["foam"], br_foam * 1.35 * alive, br)

    # =========================================================================
    # 6. DIM FOR BUILD BLACKOUT, THEN VOCAL/LEAD MORSE HERO ON TOP
    # =========================================================================
    rgb *= s.light

    hero_pow = max(st["flare"], 0.55 * h.level * h.on) * s.hero_light * alive
    if hero_pow > 0.03:
        # Crisp golden Morse pulse across the front bottom cable & front posts, position mapped to pitch
        fb = st["front_bot"]
        dot_b = np.clip(1.0 - np.abs(st["x"][fb] - st["note_pos"]) / 0.24, 0.0, 1.0)
        rgb[fb] *= (1.0 - 0.60 * dot_b * hero_pow)[:, None]
        add(rgb, c["signal"], dot_b * hero_pow * 1.20, fb)
        # Echo high on front top horizon (keeping the ship's tar-black hull intact!)
        ft = st["front_top"]
        dot_t = np.clip(1.0 - np.abs(st["x"][ft] - st["note_pos"]) / 0.20, 0.0, 1.0)
        add(rgb, c["lantern"], dot_t * hero_pow * 0.90, ft)
