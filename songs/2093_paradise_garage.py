"""The walk up to the Garage: a long diagonal ramp cuts through the cube from the low front-left
corner up to the high back-right door, flanked by tiny ruby runway dots while dark silhouettes
climb steadily toward the thumping doorway. Each time the door opens on vocal swells and phrases,
a warm slab of amber light spills out and tumbles down the ramp around the climbing silhouettes.

The drop puts you inside Paradise Garage: the ramp vanishes, and all four corner posts become
towering sound-system stacks with pulsing cabinets that blow warm waves of amber and ivory-peach
air inward along the rails toward the centre of the floor. Later scenes pan stereo air gusts
between left and right stacks, step pressure up from sub-bins to top horns, and double the inward
warmth on the second drop.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Paradise Garage", "artist": "Never Dull", "bpm": 122.0, "seconds": 230}
SWATCHES = {
    "ruby": "#e80c38",
    "amber": "#ff9210",
    "warm": "#ffe6b4",
    "velvet": "#880828",
}
KNOBS = {
    "air": Knob(1.0, 0.3, 1.8),
    "stacks": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "door": Pad("fire", "amber"),
    "outside": Pad("hold", "ruby"),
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

    # Diagonal entry ramp plane: y = 0.65 * x - 0.35 * z
    # Passes EXACTLY through low front-left corner 1 (-1,-1,+1) and high back-right corner 6 (+1,+1,-1),
    # and cuts across the front-right post at y = +0.30 so the crowd sees the whole rising slope!
    ramp_off = (y - 0.65 * x + 0.35 * z).astype(np.float32)
    # Progress along the ramp: 0 at low front-left corner 1, 1 at high back-right door corner 6
    ramp_u = np.clip((0.5 + 0.19 * x + 0.19 * y - 0.12 * z), 0.0, 1.0).astype(np.float32)
    # Better exact linear projection from (-1,-1,+1) to (+1,+1,-1): dot with (+1,+1,-1) in [-3, +3] -> [0, 1]
    ramp_u = ((x + y - z + 3.0) / 6.0).astype(np.float32)

    # Ramp LEDs: broader diagonal slope band so the wireframe clearly shows one long continuous ramp,
    # flanked by two parallel rows of crisp tiny ruby runway dots!
    ramp_idx = np.flatnonzero(np.abs(ramp_off) < 0.56)
    ru = ramp_u[ramp_idx]
    roff = np.abs(ramp_off[ramp_idx])
    # Two crisp dotted ruby runway strips flanking either side of the ramp
    runway_dots = ((ru * 14.0) % 1.0 < 0.34) & (roff > 0.22) & (roff < 0.52)
    # Full ramp surface between the runway strips for falling slabs of amber light
    ramp_slab_w = np.clip((0.46 - roff) * 4.5, 0.0, 1.0).astype(np.float32)

    # Door at high back-right corner 6 + front-top-right jamb leak (corner 7)
    door_d = np.linalg.norm(cube.xyz - cube.corner_xyz[6], axis=1).astype(np.float32)
    door_idx = np.flatnonzero(door_d < 0.85)
    door_w = np.clip((0.78 - door_d[door_idx]) * 2.2, 0.0, 1.0).astype(np.float32)
    jamb_d = np.linalg.norm(cube.xyz - cube.corner_xyz[7], axis=1).astype(np.float32)
    jamb_idx = np.flatnonzero(jamb_d < 0.52)
    jamb_w = np.clip((0.46 - jamb_d[jamb_idx]) * 3.5, 0.0, 1.0).astype(np.float32)

    # Interior: the four towering speaker stacks (posts) and horizontal rails carrying inward warm air!
    all_posts = np.flatnonzero(at.post)
    ap_x, ap_y, ap_z = x[all_posts], y[all_posts], z[all_posts]
    ap_y01 = ((ap_y + 1.0) * 0.5).astype(np.float32)
    # 5 stacked speaker cabinets per post with crisp dark bezel lines between cabinets
    cab_slot = (ap_y01 * 5.0) % 1.0
    ap_cabinet = ((cab_slot > 0.19) & (cab_slot < 0.81)).astype(np.float32)
    ap_front = np.where(ap_z > 0.5, 1.0, 0.58).astype(np.float32)
    ap_left = (ap_x < 0).astype(np.float32)

    # Horizontal rails: distance INWARD from the nearest corner post (0 at post, 1 at rail midpoint!)
    rails = np.flatnonzero(cube.rails)
    rx, ry, rz = x[rails], y[rails], z[rails]
    # For x-rails (|z|>0.8), inward progress is 1 - |x|; for z-rails (|x|>0.8), inward progress is 1 - |z|
    r_inward = np.where(np.abs(rz) > np.abs(rx), 1.0 - np.abs(rx), 1.0 - np.abs(rz)).astype(np.float32)
    r_front = np.where(rz > 0.6, 1.0, np.where(rz > -0.6, 0.52, 0.24)).astype(np.float32)
    r_top = (ry > 0.0).astype(np.float32)
    r_left = (rx < 0.0).astype(np.float32)

    # Front corners for subtle velvet/ivory disco accents inside the Garage
    front_corners = np.flatnonzero(at.corner & (z > 0.6))
    fc_top = (y[front_corners] > 0.0).astype(np.float32)

    return {
        "hero": Hero("voice", 320, 1100),
        "score": Score(),
        "grain_p": at.grain[all_posts],
        "grain_r": at.grain[rails],
        "ramp_idx": ramp_idx,
        "ru": ru,
        "runway_dots": runway_dots.astype(np.float32),
        "ramp_slab_w": ramp_slab_w,
        "ramp_front": np.where(z[ramp_idx] > 0.35, 1.0, 0.68).astype(np.float32),
        "door_idx": door_idx,
        "door_w": door_w,
        "jamb_idx": jamb_idx,
        "jamb_w": jamb_w,
        "all_posts": all_posts,
        "ap_y01": ap_y01,
        "ap_cabinet": ap_cabinet,
        "ap_front": ap_front,
        "ap_left": ap_left,
        "rails": rails,
        "r_inward": r_inward,
        "r_front": r_front,
        "r_top": r_top,
        "r_left": r_left,
        "front_corners": front_corners,
        "fc_top": fc_top,
        # State
        "clock": 0.0,
        "walk": 0.0,         # climbing silhouettes progress
        "slabs": [],         # falling amber slabs down the ramp: [u_pos, width, strength]
        "gusts": [],         # inward warm air waves inside the Garage: [inward_pos, side_mode, kind, age]
        "kick": 9.0,
        "snap": 9.0,
        "bass": 0.0,
        "flare": 0.0,
        "door_open": 0.0,
        "beat_n": 0,
        "door_wait": 0.0,
    }


def _open_door(st, strength=1.0):
    st["door_open"] = 1.0
    st["slabs"] = st["slabs"][-4:] + [[1.04, 0.22, float(strength)]]


def _blow_gust(st, side_mode=0, kind=0):
    # side_mode: 0=all 4 stacks, 1=left stacks, 2=right stacks; kind: 0=amber bass, 1=warm horn
    st["gusts"] = st["gusts"][-6:] + [[0.0, int(side_mode), int(kind), 0.0]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st["slabs"].clear()
        st["gusts"].clear()
        st.update(clock=0.0, walk=0.0, kick=9.0, snap=9.0, bass=0.0,
                  flare=0.0, door_open=0.0, beat_n=0, door_wait=0.0)

    alive = min(1.0, 3.0 * f.energy + 0.12)
    air_k = float(f.knob["air"])
    stack_k = float(f.knob["stacks"])
    outside_hold = f.pad["outside"].held

    st["clock"] += beats * way
    st["door_wait"] += beats
    if ear.beat:
        st["beat_n"] += 1
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))
    st["door_open"] *= np.exp(-beats / 0.9)

    if h.note:
        st["flare"] = 1.0
    st["flare"] *= np.exp(-beats / 0.55)

    # Are we INSIDE Paradise Garage (Chorus/drop) or OUTSIDE walking up the ramp?
    # Stay reliably inside through the full Chorus even if a phrase breathes slightly
    in_chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    inside_club = (s.drops > 0 and (s.storm > 0.38 or in_chorus)) and not outside_hold
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4 if inside_club else -1
    block8 = (st["beat_n"] // 8) % 2
    block16 = (st["beat_n"] // 16) % 2

    # Hold down tightly right before entering the club so the drop contrast is huge (+10%+)
    building = (not inside_club) and (s.togo < 10) and (s.since > 6)
    hold_down = 1.0
    if building:
        hold_down = 0.28 + 0.72 * np.clip((s.togo - 1.5) / 8.5, 0.0, 1.0)

    ruby, amber, warm, velvet = c["ruby"], c["amber"], c["warm"], c["velvet"]

    if s.drop and not outside_hold:
        st["slabs"].clear()
        st["gusts"].clear()
        # Instant massive warm air gust blowing inward from all four stacks on beat 1!
        _blow_gust(st, 0, 0)
        _blow_gust(st, 0, 1)
    if f.pad["door"].pressed:
        if inside_club:
            _blow_gust(st, 0, 1)
            _blow_gust(st, 0, 0)
        else:
            _open_door(st, 1.25)

    # ==========================================================================================
    # PART A: OUTSIDE — THE WALK UP TO THE GARAGE (diagonal ramp, ruby runway, silhouettes, door)
    # ==========================================================================================
    if not inside_club:
        # Advance climbing silhouettes steadily up the ramp toward the thumping door
        climb_rate = (0.09 + 0.07 * s.drive) * way
        st["walk"] = (st["walk"] + beats * climb_rate) % 1.0

        # Silhouettes: 3 crisp dark cutouts climbing up the ramp (width ~0.07 each)
        ru = st["ru"]
        sil_mask = np.ones_like(ru)
        for k in range(3):
            su = (st["walk"] + k / 3.0) % 1.0
            # Dark body of the climbing silhouette (cuts out the falling amber light!)
            in_body = np.abs(ru - su) < 0.048
            sil_mask = np.where(in_body, 0.08, sil_mask)

        # Tiny ruby runway lights either side of the slope (crisp glowing beads guiding up the ramp)
        runway_pulse = 0.62 + 0.28 * ear.thump * s.drive + 0.14 * np.sin(ru * 18.0 - st["clock"] * 2.0)
        paint(rgb, st["ramp_idx"], ruby, st["runway_dots"] * runway_pulse * st["ramp_front"] * 1.05 * alive * hold_down)

        # Subtle velvet silhouette rim so you see people climbing even between door openings
        rim = np.zeros_like(ru)
        for k in range(3):
            su = (st["walk"] + k / 3.0) % 1.0
            d = np.abs(ru - su)
            rim = np.maximum(rim, np.clip((0.025 - np.abs(d - 0.055)) * 45.0, 0.0, 1.0))
        paint(rgb, st["ramp_idx"], velvet * 1.15, rim * st["ramp_slab_w"] * (0.45 + 0.35 * s.drive) * alive * hold_down)

        # The door at the top thumps on every kick!
        thump = np.exp(-st["kick"] / 0.30) * (0.45 + 0.55 * s.drive)
        door_lvl = (0.28 + 0.72 * thump + 0.45 * st["door_open"]) * alive * hold_down
        paint(rgb, st["door_idx"], velvet * 0.55 + amber * 0.55, st["door_w"] * door_lvl)
        # Front-right top jamb glows warmly when the door thumps so the crowd feels the bass behind it
        paint(rgb, st["jamb_idx"], amber * 0.7 + ruby * 0.3, st["jamb_w"] * door_lvl * 0.78)

        # Trigger falling slabs of amber whenever the door opens (vocal phrase or every 4 beats)
        if not building and st["door_wait"] > 1.8:
            if h.note or (ear.beat and st["beat_n"] % 4 == 0 and s.drive > 0.35):
                _open_door(st, 0.85 + 0.35 * max(h.level, ear.thump))
                st["door_wait"] = 0.0

        # Move & draw falling amber slabs spilling down the ramp from u=1 -> u=0!
        for sl in st["slabs"]:
            sl[0] -= beats * 0.34 * max(0.6, air_k)
        st["slabs"] = [sl for sl in st["slabs"] if sl[0] > -0.25]
        for u_pos, half_w, strength in st["slabs"]:
            hw = half_w * (0.7 + 0.3 * air_k)
            slab_m = np.clip((hw - np.abs(ru - u_pos)) * 18.0, 0.0, 1.0) * st["ramp_slab_w"]
            # Silhouettes stand out as DARK cutouts right inside the spilling amber slab!
            lit_slab = slab_m * sil_mask * strength * alive * hold_down
            # Hotter warm-ivory leading edge of the door spill
            hot = np.clip(1.0 - np.abs(ru - (u_pos - hw * 0.55)) * 12.0, 0.0, 1.0)
            paint(rgb, st["ramp_idx"], amber, lit_slab * 0.82)
            paint(rgb, st["ramp_idx"], warm, lit_slab * hot * 0.55)

    # ==========================================================================================
    # PART B: INSIDE PARADISE GARAGE — FOUR TOWERING SPEAKER STACKS BLOWING WARM AIR INWARD!
    # ==========================================================================================
    else:
        # Advance & spawn warm air waves blowing inward from the four corner stacks
        if ear.kick or (act == 3 and ear.beat):
            if act == 1:
                side_mode = 1 if (st["beat_n"] % 2 == 0) else 2
            else:
                side_mode = 0
            _blow_gust(st, side_mode, 0)
        if ear.snap:
            _blow_gust(st, 0 if act != 1 else (2 if block8 == 0 else 1), 1)

        gust_speed = (0.72 if act != 3 else 0.92) * max(0.55, air_k)
        for g in st["gusts"]:
            g[0] += beats * gust_speed
            g[3] += beats
        st["gusts"] = [g for g in st["gusts"] if g[0] < 1.25]

        # 1. THE FOUR SPEAKER STACKS (all 4 corner posts, divided into pulsing stacked cabinets!)
        ap_y01 = st["ap_y01"]
        cab = st["ap_cabinet"]
        # Kick pumps lower sub-cabinets hardest; snare/horn flares upper tweeter cabinets!
        kick_e = np.exp(-st["kick"] / 0.36)
        snap_e = np.exp(-st["snap"] / 0.28)

        if act == 1:
            # Stereo call-and-response between left and right stacks
            left_on = 1.0 if (st["beat_n"] % 2 == 0) else 0.38
            right_on = 0.38 if (st["beat_n"] % 2 == 0) else 1.0
            side_w = np.where(st["ap_left"] > 0.5, left_on, right_on)
        else:
            side_w = 1.0

        if act == 2:
            # Sub-pressure climbs up the stack from bottom woofers to top horns on each beat!
            climb_y = min(1.05, st["kick"] * 1.45)
            cab_wave = np.clip((0.32 - np.abs(ap_y01 - climb_y)) * 5.0, 0.0, 1.0)
            sub_p = (0.28 + 0.78 * cab_wave + 0.35 * st["bass"]) * cab
        else:
            # Woofer excursion: deep warm bass glow in bottom & mid cabinets + crisp kick punch
            sub_zone = np.clip(1.15 - ap_y01 * 0.75, 0.25, 1.0)
            sub_p = (0.34 + 0.58 * kick_e + 0.42 * st["bass"]) * sub_zone * cab

        stack_lvl = sub_p * side_w * st["ap_front"] * stack_k * alive
        # Deep velvet base on cabinet frames + rich glowing amber woofers
        paint(rgb, st["all_posts"], velvet * 0.75, cab * 0.30 * st["ap_front"] * alive)
        paint(rgb, st["all_posts"], amber, stack_lvl * 0.92)

        # Upper horn tweeters on all four stacks snap warm ivory-peach on every clap/snare!
        if snap_e > 0.04:
            horn = np.clip((ap_y01 - 0.55) * 3.5, 0.0, 1.0) * cab
            paint(rgb, st["all_posts"], warm, horn * snap_e * st["ap_front"] * 1.15 * alive)

        # 2. WARM AIR WAVES BLOWING INWARD FROM THE STACKS ALONG THE RAILS!
        r_in = st["r_inward"]  # 0 at the speaker post -> 1 at the midpoint between stacks!
        r_front = st["r_front"]
        for pos, side_mode, kind, age in st["gusts"]:
            fade = np.clip(1.0 - pos / 1.15, 0.0, 1.0) ** 1.1
            width = (0.20 if kind == 0 else 0.16) * (0.7 + 0.3 * air_k)
            # Crisp warm wave blowing inward from both ends toward the centre of every rail
            wave = np.clip((width - np.abs(r_in - pos)) * 12.0, 0.0, 1.0)
            if side_mode == 1:
                wave *= np.where(st["r_left"] > 0.5, 1.0, 0.25)
            elif side_mode == 2:
                wave *= np.where(st["r_left"] < 0.5, 1.0, 0.25)
            if kind == 1:
                # Snare/horn air travels primarily across the TOP rails (tweeter height!)
                wave *= (0.30 + 0.70 * st["r_top"])
                tone = warm
                gain = 1.10
            else:
                # Bass/kick air pours widest along BOTTOM & FRONT rails, meeting in a warm center swell!
                wave *= (0.45 + 0.55 * (1.0 - st["r_top"])) if act != 3 else 0.90
                tone = amber if (act != 1 or block8 == 0) else (amber * 0.65 + ruby * 0.45)
                gain = 1.05
            paint(rgb, st["rails"], tone, wave * fade * r_front * gain * alive)

        # Hi-hats: warm golden disco shimmer suspended in the air along the front rails
        if ear.air > 0.25:
            shimmer = ((st["grain_r"] + 0.31 * int(st["clock"] * 4)) % 1.0) < (0.065 * ear.air)
            if shimmer.any():
                paint(rgb, st["rails"], warm, shimmer.astype(np.float32) * r_front * 0.75 * alive)

        # Front corners glow deep ruby-velvet on the offbeat (keeping the Garage's lush club warmth)
        offbeat = max(0.0, 1.0 - abs(f.audio.beat - 0.5) * 4.0)
        paint(rgb, st["front_corners"], ruby * 0.8 + amber * 0.2,
              np.full(st["front_corners"].size, (0.20 + 0.38 * offbeat) * alive, np.float32))

    # Fade world before a drop
    rgb *= s.light

    # ==========================================================================================
    # PART C: HERO — VOCAL / GARAGE STRINGS & HORNS (always brightest & on the front!)
    # ==========================================================================================
    hero_gain = s.hero_light * alive * max(0.25, h.level * 0.9 + st["flare"])
    if hero_gain > 0.06:
        if not inside_club:
            # Outside: vocal/horn phrase flashes a crisp warm peach-amber beam right at the door
            # and glints along the ruby ramp edge at pitch height!
            paint(rgb, st["jamb_idx"], warm, st["jamb_w"] * st["flare"] * 1.15 * s.hero_light * alive)
            spot_u = 0.20 + 0.70 * h.pitch
            glint = np.clip((0.11 - np.abs(st["ru"] - spot_u)) * 18.0, 0.0, 1.0) * st["ramp_slab_w"]
            paint(rgb, st["ramp_idx"], warm, glint * max(st["flare"], 0.45 * h.level) * st["ramp_front"] * s.hero_light * alive)
        else:
            # Inside: warm ivory-peach acoustic ribbon pulsing at vocal pitch height across the two FRONT stacks!
            pitch_y = 0.15 + 0.72 * h.pitch
            ribbon = np.clip((0.15 + 0.06 * st["flare"] - np.abs(st["ap_y01"] - pitch_y)) * 18.0, 0.0, 1.0)
            front_only = (st["ap_front"] > 0.8).astype(np.float32)
            paint(rgb, st["all_posts"], warm, ribbon * front_only * max(st["flare"], 0.60 * h.level) * 1.35 * s.hero_light * alive)

    f.light("door", amber, 0.30 + 0.70 * max(st["door_open"], st["flare"]))
    f.light("outside", ruby, 0.25 + 0.75 * (1.0 if outside_hold or not inside_club else 0.2))
