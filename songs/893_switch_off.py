"""The white phosphor dot left on an old CRT telly after it's switched off, facing the crowd.

In the quiet intro and breakdown, one stark white phosphor dot shrinks at the centre of the front
screen, ringed only by a tight halo of cold ash-blue persistence while the rest of the cube stays
dark; each vocal phrase jolts the beam so a thin horizontal scanline flicks across the front posts
and collapses back into the dot. Before a drop the picture folds inward to that lone trembling
point. At the drop a single wide white line blasts across the equator and tears open into crisp,
hard-edged cyan and ash-blue scanlines with clear dark between them: kicks slam vertical hold
waves outward from the centre, snares rip white horizontal sync tears across the front rails,
bass widens magnetic bands along the tube housing, and Chet Faker's voice dances as a bright white
oscilloscope bar on the front posts. Every eight bars the tube shifts between locked scanlines,
a rolling vertical-hold blanking bar, rhythmic half-screen collapses and expanding degauss rings;
the second drop ignites warm cathode-heater amber reflections in the rear tube.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin

API = 1
SONG = {"title": "Left Alone", "artist": "Flume, Chet Faker", "bpm": 170.0, "seconds": 210}
SWATCHES = {
    "dot": "#f5fcff",
    "cyan": "#1ec8ff",
    "ash": "#2466b8",
    "tube": "#0d2b66",
    "cathode": "#ff7e28",
}
KNOBS = {
    "hold": Knob(1.0, 0.2, 2.0),
    "phosphor": Knob(1.0, 0.3, 1.5),
}
PADS = {
    "switchoff": Pad("hold", "dot"),
    "degauss": Pad("fire", "cyan"),
}


def paint(rgb, tone, much, where=None):
    lit = np.flatnonzero(much > 0.008)
    if not lit.size:
        return
    idx = lit if where is None else where[lit]
    rgb[idx] += much[lit].astype(np.float32)[:, None] * tone


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    fposts = np.flatnonzero(at.post & (z > 0.72))
    bposts = np.flatnonzero(at.post & (z < -0.72))
    frails = np.flatnonzero((~at.post) & (z > 0.72))
    ftop = np.flatnonzero((~at.post) & (z > 0.72) & (y > 0.5))
    fbot = np.flatnonzero((~at.post) & (z > 0.72) & (y < -0.5))
    depth = np.flatnonzero(np.abs(z) <= 0.76)

    # Radial distance from the centre of the front screen (0, 0, 1)
    r_front = np.sqrt(x * x + y * y + (z - 1.0) ** 2).astype(np.float32)
    f_x = np.abs(x[frails]).astype(np.float32)
    f_y = np.abs(y[fposts]).astype(np.float32)

    return {
        "hero": Hero("voice", 280, 950),
        "score": Score(),
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "fposts": fposts,
        "bposts": bposts,
        "frails": frails,
        "ftop": ftop,
        "fbot": fbot,
        "depth": depth,
        "r_front": r_front,
        "f_x": f_x,
        "f_y": f_y,
        "grain": at.grain,
        "clock": 0.0,
        "scan": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "snap_dir": 1.0,
        "bass": 0.0,
        "voice_y": 0.0,
        "voice_glow": 0.0,
        "open": 0.08,
        "line_flash": 0.0,
        "degauss": 9.0,
        "degauss_cd": 0.0,
        "beat_n": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)

    if f.discontinuity:
        st.update(
            clock=0.0, scan=0.0, kick=9.0, snap=9.0, bass=0.0,
            voice_glow=0.0, open=0.08, line_flash=0.0, degauss=9.0, beat_n=0,
        )

    alive = max(0.16, min(1.0, 0.16 + 2.6 * f.energy))
    hold_spd = float(f.knob["hold"])
    phos = float(f.knob["phosphor"])
    sw_off = bool(f.pad["switchoff"].held)

    st["clock"] += beats * way
    st["degauss_cd"] = max(0.0, st["degauss_cd"] - f.dt)
    if f.pad["degauss"].pressed and st["degauss_cd"] <= 0.0:
        st["degauss"] = 0.0
        st["degauss_cd"] = 0.45

    if ear.beat:
        st["beat_n"] += 1
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["snap_dir"] *= -1.0
    else:
        st["snap"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-beats / (0.12 if ear.rumble > st["bass"] else 0.42)))

    if h.note:
        st["voice_glow"] = 1.0
        st["voice_y"] += ((h.pitch * 1.4 - 0.7) - st["voice_y"]) * 0.75
    elif h.on:
        st["voice_glow"] = max(st["voice_glow"] * np.exp(-beats / 0.65), 0.50 * h.level)
        st["voice_y"] += ((h.pitch * 1.4 - 0.7) - st["voice_y"]) * (1.0 - np.exp(-beats / 0.30))
    else:
        st["voice_glow"] *= np.exp(-beats / 0.50)

    raging = s.storm > 0.45 or (s.drops > 0 and s.drive > 0.60)
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4

    if s.drop:
        st["line_flash"] = 1.0
        st["degauss"] = 0.0
        st["open"] = 0.08
    st["line_flash"] *= np.exp(-beats / 0.95)
    st["degauss"] += beats * 1.4 * hold_spd

    # Screen aperture (0.06 = lone dot, 1.0 = full open CRT screen)
    pre_drop = (s.togo < 8.5 and s.since > 4.0)
    if sw_off:
        want_open = 0.06
    elif pre_drop:
        # Collapse tightly into the shrinking phosphor dot before the drop
        want_open = 0.06 + 0.06 * max(0.0, (s.togo - 1.0) / 7.5)
    elif raging:
        if act == 2:
            # Rhythmic switch-off fold: pinches to a thin horizontal line every 4 beats, then snaps open
            cycle = (st["clock"] % 4.0) / 4.0
            want_open = 0.14 + 0.86 * (1.0 - np.sin(np.pi * cycle) ** 2 * 0.88)
        else:
            want_open = 0.84 + 0.16 * ear.thump
    else:
        # Intro / breakdown: stays collapsed as the lone dot (only slight breath if drive > 0.5)
        want_open = 0.07 + 0.10 * max(0.0, s.drive - 0.45)

    rate = 0.22 if want_open > st["open"] else 0.55
    st["open"] += (want_open - st["open"]) * (1.0 - np.exp(-beats / rate))
    aperture = float(np.clip(st["open"], 0.05, 1.0))
    st["scan"] += beats * way * hold_spd * (0.60 + 0.65 * s.drive + 0.45 * (act == 1))

    x, y, z = st["x"], st["y"], st["z"]
    fp, bp, fr, dp = st["fposts"], st["bposts"], st["frails"], st["depth"]

    # --- 1. Switched-Off Dot: stark white dot + tight ash-blue halo on front face ---
    dot_mode = max(0.0, 1.0 - max(0.0, aperture - 0.08) * 3.2)
    if dot_mode > 0.02 or sw_off:
        d_scale = max(dot_mode, 1.0 if sw_off else 0.0)
        # Tight dot shrinking smoothly as calm grows (stays crisp and small!)
        shrink = 0.13 * (1.0 - 0.45 * min(1.0, s.calm / 20.0)) + 0.08 * st["voice_glow"]
        if pre_drop:
            shrink = 0.06 + 0.09 * max(0.0, s.togo / 8.5)
        # Dot sits cleanly at x=0 on front bottom & top rails, and a tiny horizontal pinpoint at y=0 on front posts
        dot_x = np.clip((shrink - st["f_x"]) * 26.0, 0.0, 1.0)
        dot_y = np.clip((shrink * 0.65 - st["f_y"]) * 26.0, 0.0, 1.0)
        pulse = 0.80 + 0.20 * np.sin(st["clock"] * 1.6) + 0.45 * st["voice_glow"]
        paint(rgb, c["dot"], dot_x * d_scale * pulse * alive, fr)
        paint(rgb, c["dot"], dot_y * d_scale * pulse * alive, fp)
        # Tight cold ash-blue phosphor halo right around the dot (NOT lighting whole rails!)
        halo_x = np.clip((shrink * 2.2 - st["f_x"]) * 9.0, 0.0, 1.0) * (1.0 - dot_x * 0.7)
        halo_y = np.clip((shrink * 2.1 - st["f_y"]) * 9.0, 0.0, 1.0) * (1.0 - dot_y * 0.7)
        paint(rgb, c["ash"], halo_x * d_scale * 0.58 * phos * alive, fr)
        paint(rgb, c["ash"], halo_y * d_scale * 0.58 * phos * alive, fp)
        # Vocal flicker: when voice hits in breakdown, the wide horizontal scanline briefly tries to open on front posts
        if st["voice_glow"] > 0.12 and not sw_off:
            try_h = 0.08 + 0.36 * st["voice_glow"]
            flick = np.clip((try_h - st["f_y"]) * 18.0, 0.0, 1.0)
            paint(rgb, c["cyan"], flick * st["voice_glow"] * d_scale * 0.65 * alive, fp)

    # --- 2. Open CRT Picture: crisp scanlines with real dark between them ---
    pic = np.clip((aperture - 0.16) / 0.84, 0.0, 1.0) * (0.0 if sw_off else 1.0)
    if pic > 0.02:
        go = max(s.drive, s.storm) * alive
        vis_y = np.clip((aperture * 1.04 - np.abs(y)) * 16.0, 0.0, 1.0)
        # Dim raster during degauss ring scene so the ring cuts cleanly across dark space
        bg_dim = 0.42 if act == 3 else 1.0

        # Crisp horizontal scanlines (clear dark gaps between lines!)
        freq = 3.6 if act != 1 else 2.5
        phase = y[fp] * freq - st["scan"] * (1.35 if act == 1 else 0.75)
        scan_f = np.clip((0.21 + 0.09 * st["bass"] - np.abs(phase - np.rint(phase))) * 14.0, 0.0, 1.0)

        blank_f = 1.0
        if act == 1:
            # Rolling vertical-hold blanking bar sweeping upward with sharp white retrace edge
            bar_y = ((st["scan"] * 0.52) % 2.4) - 1.2
            dist_bar = np.abs(y[fp] - bar_y)
            blank_f = np.clip((dist_bar - 0.32) * 12.0, 0.0, 1.0)
            retrace = np.clip((0.08 - np.abs(dist_bar - 0.36)) * 26.0, 0.0, 1.0)
            paint(rgb, c["dot"], retrace * pic * go * 1.05, fp)

        f_raster = scan_f * vis_y[fp] * blank_f * bg_dim
        paint(rgb, c["ash"], f_raster * pic * (0.55 + 0.40 * go) * phos, fp)
        paint(rgb, c["cyan"], (f_raster ** 2) * pic * (0.50 + 0.55 * st["bass"]) * go, fp)

        # Scene 2 pinch line: bright white equator when picture folds tight
        if act == 2 and aperture < 0.45:
            pinch = np.clip((0.45 - aperture) / 0.31, 0.0, 1.0)
            eq = np.clip((0.12 - st["f_y"]) * 20.0, 0.0, 1.0)
            paint(rgb, c["dot"], eq * pinch * 1.1 * go, fp)

        # Rear tube reflections: sparse and ONLY strong on 2nd drop (warm cathode amber!)
        b_phase = y[bp] * 3.0 + st["scan"] * 0.7
        b_scan = np.clip((0.17 + 0.08 * st["bass"] - np.abs(b_phase - np.rint(b_phase))) * 14.0, 0.0, 1.0)
        b_vis = vis_y[bp] * bg_dim
        if second:
            paint(rgb, c["cathode"], b_scan * b_vis * pic * 0.76 * go, bp)
        else:
            paint(rgb, c["tube"], b_scan * b_vis * pic * 0.56 * go * phos, bp)

        # Kick: sharp vertical deflection wave blasting up & down front posts from equator
        k = st["kick"]
        if k < 1.2:
            k_fade = np.clip(1.0 - k / 1.2, 0.0, 1.0) ** 1.35
            front_pos = 0.06 + 1.10 * k
            wave_f = np.clip((0.15 - np.abs(st["f_y"] - front_pos)) * 16.0, 0.0, 1.0)
            paint(rgb, c["cyan"], wave_f * k_fade * pic * (0.95 + 0.30 * go), fp)
            paint(rgb, c["dot"], (wave_f ** 2) * k_fade * pic * 0.75 * go, fp)
            # Rear tube kick pulse (amber on 2nd drop, ash on 1st)
            wave_b = np.clip((0.14 - np.abs(np.abs(y[bp]) - front_pos)) * 14.0, 0.0, 1.0)
            paint(rgb, c["cathode"] if second else c["ash"], wave_b * k_fade * pic * 0.60 * go, bp)

        # Snare: razor-sharp horizontal sync tear shooting across front top/bottom rails + depth echo
        sn = st["snap"]
        if sn < 0.95:
            sn_fade = np.clip(1.0 - sn / 0.95, 0.0, 1.0)
            lead_x = st["snap_dir"] * (-1.05 + 2.10 * min(1.0, sn * 1.5))
            tear = np.clip((0.24 - np.abs(x[fr] - lead_x)) * 14.0, 0.0, 1.0)
            paint(rgb, c["dot"], tear * sn_fade * pic * 1.15 * go, fr)
            paint(rgb, c["cyan"], np.clip((0.36 - np.abs(x[fr] - lead_x)) * 8.0, 0.0, 1.0) * sn_fade * pic * 0.45 * go, fr)
            lead_z = 1.0 - 2.0 * min(1.0, sn * 1.35)
            d_tear = np.clip((0.20 - np.abs(z[dp] - lead_z)) * 12.0, 0.0, 1.0)
            paint(rgb, c["cyan"], d_tear * sn_fade * pic * 0.55 * go, dp)

        # Bass: crisp magnetic deflection brackets on front rails & travelling tube pulses on depth rails
        if st["bass"] > 0.16:
            b_str = st["bass"] * pic * go * bg_dim
            span_b = 0.16 + 0.54 * st["bass"]
            bracket = np.clip((0.17 - np.abs(st["f_x"] - span_b)) * 14.0, 0.0, 1.0)
            paint(rgb, c["ash"], bracket * b_str * 0.95 * phos, fr)
            paint(rgb, c["cyan"], (bracket ** 2) * b_str * 0.55, fr)
            d_pos = ((z[dp] * 1.6 - st["scan"] * 0.95) % 1.0) - 0.5
            d_bar = np.clip((0.16 - np.abs(d_pos)) * 16.0, 0.0, 1.0)
            paint(rgb, c["cathode"] if second else c["ash"], d_bar * b_str * 0.70 * phos, dp)

        # Scene 3: Expanding concentric degauss ring radiating from front screen centre
        if act == 3:
            ring_r = (st["clock"] % 2.0) * 1.45
            ring = skin(st["r_front"] - ring_r, 0.12)
            fade_r = np.clip(1.0 - ring_r / 2.9, 0.0, 1.0)
            paint(rgb, c["cyan"], ring * fade_r * pic * 1.05 * go)
            if second:
                ring2 = skin(st["r_front"] - ((ring_r + 1.45) % 2.9), 0.10)
                paint(rgb, c["cathode"], ring2 * pic * 0.72 * go)

        # Sparse CRT snow sparks on hi-hats (front & sides only)
        if ear.air > 0.22:
            spark = ((st["grain"] + 0.37 * int(st["clock"] * 4)) % 1.0) < (0.025 * ear.air * pic)
            idx = np.flatnonzero(spark & (z > 0.0))
            if idx.size:
                tone = c["cathode"] if (second and st["beat_n"] % 4 == 3) else c["dot"]
                rgb[idx] = np.maximum(rgb[idx], tone * (0.72 * alive))

    # --- 3. Drop Blast: the single wide horizontal line tearing open + degauss wave ---
    if st["line_flash"] > 0.02 and not sw_off:
        lf = st["line_flash"]
        # First instant: razor-bright wide horizontal line at y=0, then two scan edges tearing apart
        split = 0.08 + 1.05 * (1.0 - lf)
        edge_bar = np.clip((0.14 - np.abs(np.abs(y) - split)) * 16.0, 0.0, 1.0) * np.where(z > 0.0, 1.0, 0.55)
        paint(rgb, c["dot"], edge_bar * lf * 1.25 * alive)
        paint(rgb, c["cyan"], np.clip((0.24 - np.abs(np.abs(y) - split)) * 10.0, 0.0, 1.0) * lf * 0.75 * alive)

    if st["degauss"] < 3.0:
        dg = st["degauss"]
        dg_fade = np.clip(1.0 - dg / 3.0, 0.0, 1.0)
        dg_ring = skin(st["r_front"] - dg * 1.05, 0.13)
        paint(rgb, c["cyan"], dg_ring * dg_fade * 0.95 * alive)
        paint(rgb, c["dot"], (dg_ring ** 2) * dg_fade * 0.65 * alive)

    rgb *= s.light

    # --- 4. Hero (Chet Faker's voice): bright phosphor oscilloscope bar on front face ---
    if st["voice_glow"] > 0.06 and not sw_off and pic > 0.15:
        vg = st["voice_glow"] * alive * s.hero_light
        vy = st["voice_y"]
        near_v = np.clip((0.18 + 0.08 * h.level - np.abs(y[fp] - vy)) * 16.0, 0.0, 1.0)
        rgb[fp] *= (1.0 - 0.65 * near_v * vg)[:, None]
        paint(rgb, c["dot"], near_v * vg * 1.30, fp)
        core_v = np.clip((0.06 - np.abs(y[fp] - vy)) * 28.0, 0.0, 1.0)
        paint(rgb, c["cathode"] if second else c["cyan"], core_v * vg * 0.75, fp)
        # Matching tight pitch pip on front rails
        vx = (h.pitch * 1.5 - 0.75) * (1.0 if (st["beat_n"] % 2 == 0) else -1.0)
        pip = np.clip((0.15 + 0.08 * h.level - np.abs(x[fr] - vx)) * 16.0, 0.0, 1.0)
        paint(rgb, c["dot"], pip * vg * 1.00, fr)

    f.light("switchoff", c["dot"], 1.0 if sw_off else 0.25 + 0.75 * dot_mode)
    f.light("degauss", c["cyan"], 1.0 if st["degauss"] < 1.5 else 0.3 + 0.5 * s.storm)
