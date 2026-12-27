"""Over the falls in a barrel, on purpose.

An oak-brown cask banded by two iron hoops rides fast bottle-green water along the top rails
toward the front precipice, where the river stops at a ruled white line with cool mist curling
behind it. The calm voice glows warm amber from inside the cask, sending vocal ripples across
the brink. Before the drop the river pulls taut and narrows as the cask noses right over the
front lip and hangs half off. At the drop the front face erupts into roaring green-and-white
water plunging down into a boiling floor cauldron; the cask vanishes in the plunge, then pops
back up with one hoop gone, bobbing and tumbling through the rapids. On later scenes the
cataract splits into twin chutes and swirling gorge eddies, and on the second drop the last
hoop breaks free to spin around the frame as the cask tumbles through the flood.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Live For What I'd Die For - Loadstar Remix",
    "artist": "Jess Mills, Loadstar",
    "bpm": 172.0,
    "seconds": 252,
}
SWATCHES = {
    "river": "#00b458",
    "deep": "#00462e",
    "foam": "#dcfff6",
    "mist": "#38c8b0",
    "oak": "#e85d08",
    "iron": "#ffc448",
}
KNOBS = {
    "flow": Knob(1.0, 0.3, 2.0),
    "mist": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "plunge": Pad("fire", "foam"),
    "rock": Pad("hold", "oak"),
}
TAU = 2 * np.pi


def add(rgb, tone, mask, where=None):
    """Add colour only where mask is non-negligible."""
    lit = np.flatnonzero(mask > 0.015)
    if lit.size:
        idx = lit if where is None else where[lit]
        rgb[idx] += mask[lit].astype(np.float32)[:, None] * tone


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    p = (xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Sharp geometric slices (crowd stands at z > 0)
    top_rails = np.flatnonzero((y > 0.86) & ~at.post)
    # Ruled precipice line: outer-most strip on the top front rail
    lip_mask = (y > 0.88) & (z > 0.88) & ~at.post
    lip_outer = (y + z) > (y[lip_mask] + z[lip_mask]).max() - 0.11 if np.any(lip_mask) else lip_mask
    front_lip = np.flatnonzero(lip_mask & lip_outer)
    floor = np.flatnonzero((y < -0.86) & ~at.post)
    floor_front = np.flatnonzero((y < -0.86) & (z > 0.72) & ~at.post)
    front_face = np.flatnonzero(z > 0.84)
    front_posts = np.flatnonzero(at.post & (z > 0.78))
    back_posts = np.flatnonzero(at.post & (z < -0.78))
    side_top = np.flatnonzero((y > 0.86) & (np.abs(x) > 0.84) & ~at.post)
    side_floor = np.flatnonzero((y < -0.86) & (np.abs(x) > 0.84) & ~at.post)

    return {
        "hero": Hero("voice", 310, 1050),
        "score": Score(),
        "xyz": xyz,
        "x": x,
        "y": y,
        "z": z,
        "grain": at.grain,
        "lane": at.lane,
        "top_rails": top_rails,
        "front_lip": front_lip,
        "floor": floor,
        "floor_front": floor_front,
        "front_face": front_face,
        "front_posts": front_posts,
        "back_posts": back_posts,
        "side_top": side_top,
        "side_floor": side_floor,
        "front_x": np.abs(x[front_face]),
        "flow_pos": 0.0,
        "fall_pos": 0.0,
        "clock": 0.0,
        "cask_x": 0.0,
        "cask_y": 0.98,
        "cask_z": 0.55,
        "cask_roll": 0.0,
        "plunge": 99.0,
        "kick": 9.0,
        "snap": 9.0,
        "snap_dir": 1.0,
        "bass": 0.0,
        "thump": 0.0,
        "voice": 0.0,
        "ripple": 9.0,
        "ripple_x": 0.0,
        "hoops": 2,
        "hoop_spin": 0.0,
        "pad_cd": 9.0,
    }


def draw_cask(st, rgb, c, cx, cy, cz, yaw, pitch, roll, hoops, voice_glow, power, rock=False):
    """Draw the oak-brown cask (short cylinder with staves) and its iron hoops, fast bounding-box culled."""
    xyz = st["xyz"]
    mx, my, mz = np.float32(cx * 1.3), np.float32(cy * 1.3), np.float32(cz * 1.3)
    dx = xyz[:, 0] - mx
    dy = xyz[:, 1] - my
    dz = xyz[:, 2] - mz
    near = np.flatnonzero((np.abs(dx) < 0.78) & (np.abs(dy) < 0.78) & (np.abs(dz) < 0.78))
    if not near.size:
        return
    # Local rotation only on the small culled subset
    ca, sa = np.cos(yaw), np.sin(yaw)
    cc, sc = np.cos(pitch), np.sin(pitch)
    ce, se = np.cos(roll), np.sin(roll)
    ry = np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]], np.float32)
    rx = np.array([[1, 0, 0], [0, cc, sc], [0, -sc, cc]], np.float32)
    rz = np.array([[ce, se, 0], [-se, ce, 0], [0, 0, 1]], np.float32)
    rot = (rz @ rx @ ry).T
    loc = np.stack((dx[near], dy[near], dz[near]), axis=1) @ rot

    rn = np.hypot(loc[:, 0], loc[:, 2])
    yn = loc[:, 1]
    ayn = np.abs(yn)
    body = np.clip((0.54 - rn) * 14, 0, 1) * np.clip((0.64 - ayn) * 14, 0, 1)
    keep = np.flatnonzero(body > 0.02)
    if not keep.size:
        return
    idx = near[keep]
    b = body[keep]
    rn, yn = rn[keep], yn[keep]
    ang = np.arctan2(loc[keep, 2], loc[keep, 0])
    staves = 0.62 + 0.38 * (np.cos(ang * 7) > -0.2)

    hoop_mask = np.zeros_like(b)
    if hoops >= 1:
        hoop_mask = np.maximum(hoop_mask, np.clip((0.085 - np.abs(yn - 0.28)) * 28, 0, 1))
    if hoops >= 2:
        hoop_mask = np.maximum(hoop_mask, np.clip((0.085 - np.abs(yn + 0.28)) * 28, 0, 1))
    hoop_mask *= np.clip((0.57 - rn) * 16, 0, 1)
    if rock:
        hoop_mask = np.clip(hoop_mask * 1.35, 0, 1)

    oak_col = c["oak"] * (0.9 + 0.2 * voice_glow) + c["iron"] * (0.22 * voice_glow)
    hoop_col = c["iron"] * 0.78 + c["foam"] * 0.22
    oak_lit = b * staves * (1.0 - 0.8 * hoop_mask) * power
    hoop_lit = hoop_mask * power * (1.15 + 0.35 * voice_glow)

    # Punch clean silhouette out of water behind the cask so it reads vividly
    cover = np.clip(b * 0.92 * power, 0, 0.95)[:, None]
    rgb[idx] *= 1.0 - cover
    rgb[idx] += oak_lit[:, None] * oak_col + hoop_lit[:, None] * hoop_col


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(
            plunge=99.0,
            kick=9.0,
            snap=9.0,
            ripple=9.0,
            cask_x=0.0,
            cask_y=0.98,
            cask_z=0.55,
            hoops=2,
            pad_cd=9.0,
        )

    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3.2 * f.energy)
    flow_k = f.knob["flow"]
    mist_k = f.knob["mist"]
    rock = f.pad["rock"].held

    st["clock"] += beats * way
    st["pad_cd"] += dt
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["snap_dir"] *= -1.0
    else:
        st["snap"] += beats

    # Smooth envelopes (prevent >3/s flickering)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-dt / (0.08 if ear.rumble > st["bass"] else 0.22)))
    st["thump"] += (ear.thump - st["thump"]) * (1 - np.exp(-dt / (0.06 if ear.thump > st["thump"] else 0.22)))
    st["voice"] += (h.level - st["voice"]) * (1 - np.exp(-dt / (0.06 if h.level > st["voice"] else 0.20)))

    if h.note and st["ripple"] > 0.65:
        st["ripple"] = 0.0
        st["ripple_x"] = (h.pitch - 0.5) * 1.65
    else:
        st["ripple"] += beats

    raging = s.storm > 0.45 and s.drops > 0
    second = s.drops >= 2
    act = s.scene % 4 if raging else 0

    if s.drop or (f.pad["plunge"].pressed and st["pad_cd"] > 0.85):
        st["plunge"] = 0.0
        st["pad_cd"] = 0.0
        if s.drop:
            st["hoops"] = 1 if s.drops == 1 else 0
    st["plunge"] += beats

    if not raging and s.calm > 12 and st["plunge"] > 12:
        st["hoops"] = 2 if s.drops == 0 else 1

    # Narrow and hold back the build right before a drop so the drop leaps out brighter
    togo = s.togo
    near_drop = (togo < 12.0) and not raging and s.since > 12.0
    build_tight = np.clip((12.0 - togo) / 10.0, 0.0, 1.0) if near_drop else 0.0
    pre_hold = 1.0 - 0.55 * build_tight

    # Measured flow speeds (~1.1-1.7 Hz temporal rate so smooth, never strobing)
    st["flow_pos"] += beats * (0.28 + 0.28 * s.drive + 0.18 * raging) * flow_k * way
    st["fall_pos"] += beats * (0.48 + 0.42 * s.drive + 0.35 * raging) * flow_k * way

    # --- 1. TOP RIVER (bottle-green water gliding smoothly toward the front lip) ---
    top = st["top_rails"]
    tx, tz = st["x"][top], st["z"][top]
    # Crisp bands with real dark troughs between currents
    wave = np.sin(TAU * (tz * 0.9 - st["flow_pos"] * 0.55 + 0.18 * np.sin(tx * 2.2)))
    current = np.clip(wave * 1.35 - 0.25, 0, 1)
    river_vis = (0.48 + 0.38 * s.drive) * pre_hold * alive
    if near_drop:
        river_vis *= np.where(tz > 0.35, 1.0, 0.20)
    else:
        # Favor front half of top rails in calm so back doesn't waste lit budget
        river_vis *= np.where(tz > -0.25, 1.0, 0.45)
    add(rgb, c["deep"], current * 0.45 * river_vis, top)
    add(rgb, c["river"], np.clip(wave * 1.8 - 0.65, 0, 1) * (0.75 + 0.25 * st["bass"]) * river_vis, top)

    # --- 2. RULED WHITE PRECIPICE LINE AT THE FRONT TOP LIP ---
    lip = st["front_lip"]
    lx = st["x"][lip]
    # Crisp ruled white line — subtle ripple, never flashing
    lip_p = (0.68 + 0.25 * st["bass"] + 0.25 * raging) * alive * (0.65 + 0.35 * pre_hold)
    add(rgb, c["foam"], (0.85 + 0.15 * np.sin(lx * 4.5 + st["flow_pos"] * 1.5)) * lip_p, lip)

    # --- 3. MIST BEHIND THE LIP (upper front posts only in calm -> stark lower cube) ---
    if mist_k > 0.02:
        fp = st["front_posts"]
        fy = st["y"][fp]
        if not raging:
            # Soft cool mist hugging just below the front lip (y > 0.25)
            upper = np.clip((fy - 0.18) / 0.82, 0, 1)
            wisp = np.clip(np.sin(fy * 4.0 - st["clock"] * 0.45 + st["lane"][fp] * TAU) * 1.2 - 0.15, 0, 1)
            add(rgb, c["mist"], upper * wisp * (0.38 + 0.22 * s.drive) * mist_k * pre_hold * alive, fp)
        else:
            # Rising spray columns near the corners
            spray = np.clip(np.sin(fy * 3.2 - st["clock"] * 0.7 + st["lane"][fp] * TAU) * 1.3 - 0.25, 0, 1)
            add(rgb, c["mist"], spray * 0.42 * mist_k * alive, fp)

    # --- 4. WATERFALL & RAPIDS (sculpted green water + crisp whitewater crests, never solid white) ---
    ff = st["front_face"]
    ffx, ffy = st["x"][ff], st["y"][ff]
    drive_go = s.drive * alive

    if raging or st["plunge"] < 4.5:
        # Plunge curtain: sweeps top-to-bottom over beats 0..2.2, then settles into continuous falls
        plunge_y = 1.15 - 1.1 * st["plunge"]
        if st["plunge"] < 2.2:
            plunge_front = np.clip(1.0 - np.abs(ffy - plunge_y) / 0.55, 0, 1) * np.clip(2.2 - st["plunge"], 0, 1)
        else:
            plunge_front = np.zeros_like(ffy)

        # Two crisp falling ribbon layers with dark gaps between them
        phase1 = TAU * (ffy * 0.65 + st["fall_pos"] * 0.42 + 0.22 * np.sin(ffx * 2.8))
        phase2 = TAU * (ffy * 1.05 + st["fall_pos"] * 0.62 + st["lane"][ff] * 0.85)
        green_chute = np.clip(np.sin(phase1) * 1.55 - 0.25, 0, 1)
        foam_crest = np.clip(np.sin(phase2) * 2.2 - 1.15, 0, 1)  # thin crisp white crests (~28% duty)

        if act == 2 and st["plunge"] > 3.5:
            # Twin cataracts on the two front posts, dark emerald cavern in the middle
            cataract = np.clip((st["front_x"] - 0.52) * 3.5, 0, 1)
            green_chute *= cataract
            foam_crest *= cataract
            cavern = (1.0 - cataract) * (0.28 + 0.45 * st["bass"]) * np.clip(np.sin(ffy * 2.5 + st["clock"] * 0.4) * 1.2, 0, 1)
            add(rgb, c["deep"], cavern * alive, ff)
        elif act == 1 and st["plunge"] > 3.5:
            # Diagonal gorge rapids sweeping across the front
            dphase = TAU * ((ffy + 0.6 * ffx * st["snap_dir"]) * 0.65 + st["fall_pos"] * 0.45)
            green_chute = np.clip(np.sin(dphase) * 1.6 - 0.3, 0, 1)
            foam_crest = np.clip(np.sin(dphase * 1.5 + 0.8) * 2.2 - 1.2, 0, 1)
        elif act == 3 and st["plunge"] > 3.5:
            # Heavy flood surges: wider emerald waves, bright white spray tips
            green_chute = np.clip(green_chute * 1.15 + 0.18 * st["bass"], 0, 1)

        if second:
            add(rgb, c["deep"], green_chute * (0.55 + 0.35 * st["bass"]) * alive, ff)
            add(rgb, c["river"], green_chute * 0.72 * alive, ff)
        else:
            add(rgb, c["river"], green_chute * (0.68 + 0.32 * st["bass"]) * alive, ff)
        add(rgb, c["foam"], (foam_crest * 0.82 + plunge_front * 0.95) * alive, ff)

        # Boiling floor cauldron (front floor brightest, pulsing with plunge and bass)
        fl = st["floor"]
        flx, flz = st["x"][fl], st["z"][fl]
        cauldron_wave = np.sin(TAU * (np.hypot(flx, flz - 0.85) * 0.9 - st["fall_pos"] * 0.35) + st["lane"][fl] * 1.8)
        green_pool = np.clip(cauldron_wave * 1.35 - 0.1, 0, 1) * np.where(flz > 0.2, 1.0, 0.42)
        white_boil = np.clip(cauldron_wave * 2.1 - 1.0, 0, 1) * np.where(flz > 0.25, 1.0, 0.30)
        plunge_foam = np.clip(1.4 - np.abs(st["plunge"] - 2.3) / 1.4, 0, 1) * np.where(flz > 0.3, 0.95, 0.35)
        add(rgb, c["river"], green_pool * (0.55 + 0.4 * st["bass"]) * alive, fl)
        add(rgb, c["foam"], np.clip(white_boil * 0.85 + plunge_foam, 0, 1) * alive, fl)

        # Side rapids on upper/lower side rails during chorus scenes 1/3 or drop 2
        if act in (1, 3) or second:
            sf = st["side_floor"]
            sw = np.clip(np.sin(TAU * (st["z"][sf] * 0.75 + st["flow_pos"] * 0.45)) * 1.6 - 0.45, 0, 1)
            add(rgb, c["river"], sw * (0.55 + 0.35 * st["bass"]) * alive, sf)

    elif drive_go > 0.2:
        # Rolling pre-drop groove: thin emerald spill lines down front posts + quiet dark pool at front floor
        fp = st["front_posts"]
        fy = st["y"][fp]
        spill = np.clip(np.sin(TAU * (fy * 0.7 + st["fall_pos"] * 0.38)) * 1.8 - 0.75, 0, 1)
        add(rgb, c["river"], spill * (0.62 + 0.35 * st["bass"]) * drive_go * pre_hold, fp)
        ff_low = st["floor_front"]
        ripple_low = np.clip(np.sin(st["x"][ff_low] * 3.5 - st["flow_pos"] * 1.6) * 1.4 - 0.35, 0, 1)
        add(rgb, c["deep"], ripple_low * (0.65 + 0.35 * st["bass"]) * drive_go * pre_hold, ff_low)

    # --- 5. DRUMS (big, crisp, smooth-decaying hits so zero strobing) ---
    if drive_go > 0.18 or raging:
        drum_s = max(drive_go * 0.8, float(raging) * alive) * (1.0 if raging else pre_hold)
        # KICK: travelling emerald-and-foam surge down front posts -> floor ripple
        if st["kick"] < 1.5:
            ky = 1.15 - 1.55 * st["kick"]
            fp = st["front_posts"]
            bolt = np.clip(1.0 - np.abs(st["y"][fp] - ky) / 0.36, 0, 1) * np.clip(1.5 - st["kick"], 0, 1)
            add(rgb, c["mist"], bolt * (0.75 if raging else 0.55) * drum_s, fp)
            if raging:
                bp = st["back_posts"]
                bbolt = np.clip(1.0 - np.abs(st["y"][bp] - ky) / 0.34, 0, 1) * np.clip(1.5 - st["kick"], 0, 1)
                add(rgb, c["river"], bbolt * 0.58 * drum_s, bp)
            if st["kick"] > 0.55:
                fl = st["floor_front"]
                rad = (st["kick"] - 0.55) * 1.8
                ring = np.clip(1.0 - np.abs(np.abs(st["x"][fl]) - rad) / 0.25, 0, 1) * np.clip(1.5 - st["kick"], 0, 1)
                add(rgb, c["foam"], ring * 0.72 * drum_s, fl)

        # SNARE: horizontal spray-arc across front top/bottom rails
        if st["snap"] < 1.1:
            sweep = -1.15 + 2.2 * st["snap"]
            pos = st["x"][ff] * st["snap_dir"]
            shear = np.clip(1.0 - np.abs(pos - sweep) / 0.30, 0, 1) * np.clip(1.1 - st["snap"], 0, 1)
            rail_only = (np.abs(ffy) > 0.78).astype(np.float32)
            add(rgb, c["foam"], shear * rail_only * (0.75 if raging else 0.52) * drum_s, ff)

        # BASS: rich emerald undertow glowing up the lower front posts
        if st["bass"] > 0.18 and raging:
            fp = st["front_posts"]
            low_p = np.clip((-st["y"][fp] + 0.1) / 1.1, 0, 1)
            add(rgb, c["river"], low_p * st["bass"] * 0.48 * drum_s, fp)

    # --- 6. SECOND DROP: THE BROKEN IRON HOOP ORBITING AROUND THE CUBE (fast dot-product plane) ---
    if second and raging and st["plunge"] > 2.8:
        st["hoop_spin"] += beats * (0.42 + 0.25 * st["bass"]) * flow_k * way
        yaw = st["hoop_spin"] * 0.75
        tilt = 0.55 + 0.3 * np.sin(st["hoop_spin"] * 0.5)
        n = np.array([np.cos(yaw) * np.cos(tilt), np.sin(tilt), np.sin(yaw) * np.cos(tilt)], np.float32)
        d = np.abs(st["xyz"] @ n)
        ring_idx = np.flatnonzero(d < 0.14)
        if ring_idx.size:
            rm = np.clip((0.14 - d[ring_idx]) * 12, 0, 1)
            # Broken iron hoop: two bright orange-gold arcs
            ang = np.arctan2(st["z"][ring_idx], st["x"][ring_idx])
            broken = (np.sin(ang * 2.0 + st["hoop_spin"] * 1.8) > -0.2).astype(np.float32)
            rgb[ring_idx] += (rm * broken * (0.72 + 0.28 * st["thump"]) * alive)[:, None] * c["iron"]

    rgb *= s.light

    # --- 7. THE OAK CASK & THE CALM VOICE INSIDE (hero, drawn cleanly on top) ---
    if st["plunge"] < 3.6 and (raging or st["plunge"] < 2.2):
        if st["plunge"] < 1.25:
            frac = st["plunge"] / 1.25
            st["cask_x"] = 0.08 * np.sin(st["clock"] * 3.0)
            st["cask_y"] = 0.98 - 2.1 * (frac ** 1.65)
            st["cask_z"] = 1.0
            cask_vis = 1.0 - 0.5 * frac
        else:
            cask_vis = 0.0  # lost under the plunging whitewater!
    elif raging:
        pop = np.clip((st["plunge"] - 3.6) / 1.4, 0.0, 1.0)
        bt = st["clock"] * (0.85 if not rock else 1.7)
        if act in (0, 3):
            # Bobbing right along the front floor pool & lower front posts
            tx = 0.68 * np.sin(bt * 0.38)
            ty = -0.84 + 0.38 * np.abs(np.sin(bt * 0.7)) + 0.22 * st["thump"]
            tz = 0.98
        elif act == 1:
            # Tossed up the front posts diagonally
            tx = 0.78 * np.sin(bt * 0.52)
            ty = 0.58 * np.cos(bt * 0.44)
            tz = 0.98
        else:
            # Trapped in the swirling eddy between twin cataracts
            tx = 0.30 * np.sin(bt * 0.62)
            ty = -0.45 + 0.55 * np.sin(bt * 0.36)
            tz = 0.98
        ease = 1 - np.exp(-beats / 0.4)
        st["cask_x"] += (tx - st["cask_x"]) * ease
        st["cask_y"] += (ty - st["cask_y"]) * ease
        st["cask_z"] += (tz - st["cask_z"]) * ease
        cask_vis = pop
    else:
        if near_drop or rock:
            # Teetering right over the front brink
            tz = 1.02
            ty = 0.94 - 0.14 * build_tight
            tx = 0.20 * np.sin(st["clock"] * 0.7)
        else:
            # Riding forward toward the precipice along the top front rail
            approach = np.clip(0.35 + 0.65 * min(1.0, s.opened / 32.0), 0.35, 1.0)
            if s.calm > 6:
                approach = 0.65 + 0.3 * np.sin(st["clock"] * 0.16)
            tz = 0.52 + 0.48 * approach
            ty = 0.98 + 0.03 * np.sin(st["clock"] * 0.9)
            tx = 0.58 * np.sin(st["clock"] * 0.24)
        ease = 1 - np.exp(-beats / 0.8)
        st["cask_x"] += (tx - st["cask_x"]) * ease
        st["cask_y"] += (ty - st["cask_y"]) * ease
        st["cask_z"] += (tz - st["cask_z"]) * ease
        cask_vis = 1.0

    spin_rate = (0.35 if not raging else 1.55) * (1.7 if rock else 1.0) + 1.2 * (st["snap"] < 0.55)
    st["cask_roll"] += beats * spin_rate * way

    if cask_vis > 0.02 and alive > 0.02:
        yaw = 0.32 * np.sin(st["clock"] * 0.35) if not raging else st["cask_roll"] * 0.65
        pitch = (0.48 * build_tight + 0.15 * np.sin(st["clock"] * 1.1)) if not raging else st["cask_roll"] * 0.95
        roll = np.pi / 2 + 0.18 * np.sin(st["clock"] * 0.55) if not raging else st["cask_roll"] * 0.75
        draw_cask(
            st,
            rgb,
            c,
            st["cask_x"],
            st["cask_y"],
            st["cask_z"],
            yaw,
            pitch,
            roll,
            st["hoops"],
            st["voice"],
            cask_vis * (0.85 + 0.25 * st["voice"]) * alive * s.hero_light,
            rock=rock,
        )

    # Vocal hero ripples: warm golden ring radiating out from the cask on each phrase/note
    if st["ripple"] < 2.4 and alive > 0.02:
        rad = 0.22 + 0.92 * st["ripple"]
        dist = np.hypot(ffx - st["cask_x"], ffy - st["cask_y"])
        ring = np.clip((0.11 - np.abs(dist - rad)) * 18, 0, 1) * np.clip(1.0 - st["ripple"] / 2.4, 0, 1)
        add(rgb, c["iron"], ring * (0.82 + 0.32 * st["voice"]) * alive * s.hero_light, ff)
        lip_spot = np.clip((0.26 - np.abs(lx - st["ripple_x"])) * 8, 0, 1) * np.exp(-st["ripple"] / 0.65)
        add(rgb, c["iron"] * 0.72 + c["oak"] * 0.28, lip_spot * alive * s.hero_light, lip)

    f.light("plunge", c["foam"], 0.35 + 0.65 * float(raging or st["plunge"] < 3.0))
    f.light("rock", c["oak"], 0.35 + 0.65 * float(rock or near_drop))
