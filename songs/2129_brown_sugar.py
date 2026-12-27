"""Five strings and no sixth: five taut brown-gold lines run slantwise across the front of the cube
from top edge to floor, leaving the sixth-string top-right corner dark. A short dark barre clamps
across all five for each riff chord, slides two frets, and lifts off with a bright brass glint.

In the bare intro only the five taut strings sound on the front face. On every drop the barre flies
off and tobacco sunburst rings wide across every string and down both side faces. Through the groove
each kick blooms warm mahogany-amber sunburst, each snare slashes an ivory pick-stroke across the
strings, and the bass rumbles low in mahogany. Every eight bars the neck shifts—answering front to
sides, bending all five strings sideways in a brassy sax break, and ringing wide open."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Brown Sugar", "artist": "The Rolling Stones", "bpm": 128.45, "seconds": 229}
SWATCHES = {
    "gold": "#ffad24",
    "amber": "#e85408",
    "mahogany": "#781404",
    "brass": "#ffe488",
    "ivory": "#fff4d8",
}
KNOBS = {
    "sunburst": Knob(1.0, 0.2, 1.6),
    "bend": Knob(1.0, 0.0, 2.0),
}
PADS = {
    "strum": Pad("fire", "brass"),
    "barre": Pad("hold", "mahogany"),
}
# Five Open-G strings (spacing 0.40; the 6th-string slot at +1.08 stays dark)
STRINGS = np.array([-0.92, -0.52, -0.12, 0.28, 0.68], np.float32)


def _paint(rgb, idx, tone, amount):
    on = np.flatnonzero(amount > 0.005)
    if on.size:
        sel = idx[on]
        a = amount[on]
        rgb[sel, 0] += tone[0] * a
        rgb[sel, 1] += tone[1] * a
        rgb[sel, 2] += tone[2] * a


def setup(cube):
    at = Place(cube)
    x = at.x.astype(np.float32)
    y = at.y.astype(np.float32)
    z = at.z.astype(np.float32)
    # Slantwise fretboard coordinates: u across the five strings, v along the neck
    u = (0.76 * x - 0.65 * y).astype(np.float32)
    v = (0.65 * x + 0.76 * y).astype(np.float32)
    void = u < 0.90  # keep the missing 6th-string top-right corner dark

    front_mask = (z > 0.65) & void
    depth_mask = (z <= 0.65) & (z > -0.65) & void
    active_mask = front_mask | depth_mask

    act_idx = np.flatnonzero(active_mask)
    front_idx = np.flatnonzero(z > 0.65)
    front_void_idx = np.flatnonzero(front_mask)
    depth_idx = np.flatnonzero(depth_mask)
    low_front_idx = np.flatnonzero((y < -0.78) & ~at.post & (z > -0.25))
    top_front_idx = np.flatnonzero((y > 0.78) & ~at.post & (z > 0.55) & void)
    fpost_idx = np.flatnonzero(at.post & (z > 0.55))
    # Only the 3 front corners on the 5 strings (not the missing 6th-string top-right corner)
    fcorn_idx = np.flatnonzero(at.corner & (z > 0.55) & void)

    rad = np.hypot(x, y).astype(np.float32)
    sin_bend = np.sin(np.pi * 0.70 * (v + 0.20)).astype(np.float32)

    return {
        "hero": Hero("lead", 360, 1180),
        "bass": Hero("bass", 55, 240),
        "score": Score(fade=True),
        # Pre-indexed slices for fast rendering
        "act_idx": act_idx,
        "act_u": u[act_idx],
        "act_v": v[act_idx],
        "act_is_front": (z[act_idx] > 0.65).astype(np.float32),
        "act_sin_bend": sin_bend[act_idx],
        "act_rad": rad[act_idx],
        "front_idx": front_idx,
        "front_void_idx": front_void_idx,
        "fv_v": v[front_void_idx],
        "fv_rad": rad[front_void_idx],
        "depth_idx": depth_idx,
        "depth_rad": rad[depth_idx],
        "low_idx": low_front_idx,
        "low_x": x[low_front_idx],
        "low_front": (z[low_front_idx] > 0.65).astype(np.float32),
        "top_idx": top_front_idx,
        "top_grain": at.grain[top_front_idx],
        "fpost_idx": fpost_idx,
        "fpost_y": y[fpost_idx],
        "fpost_v": v[fpost_idx],
        "fcorn_idx": fcorn_idx,
        # Dynamic state
        "clock": 0.0,
        "clamp": 0.0,
        "fret": -0.35,
        "fret_to": -0.35,
        "strum": 9.0,
        "strum_cd": 0.0,
        "pluck": np.zeros(5, np.float32),
        "bend_amt": 0.0,
        "bend_dir": 1.0,
        "kick": 9.0,
        "snare": 9.0,
        "open_burst": 99.0,
        "note_i": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    bass = st["bass"].hear(f.audio, ear, dt, s.span)

    if f.discontinuity:
        st.update(clock=0.0, clamp=0.0, fret=-0.35, fret_to=-0.35,
                  strum=9.0, bend_amt=0.0, kick=9.0, snare=9.0, open_burst=99.0)
        st["pluck"][:] = 0.0

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.0 * f.energy)
    st["clock"] += beats * way
    st["kick"] += beats
    st["snare"] += beats
    st["strum"] += beats
    st["strum_cd"] = max(0.0, st["strum_cd"] - dt)
    st["open_burst"] += beats

    sun_k = float(f.knob["sunburst"])
    bend_k = float(f.knob["bend"])
    barre_held = f.pad["barre"].held

    # True drop event (or ear.drop after a dip) opens the sunburst wide for 12 beats
    if s.drop or (ear.drop and s.drops > 0 and st["open_burst"] > 24.0):
        st["open_burst"] = 0.0
        st["clamp"] = 0.0
        st["strum"] = 0.0
        st["pluck"][:] = 1.0

    if ear.kick:
        st["kick"] = 0.0
    if ear.snap:
        st["snare"] = 0.0

    if f.pad["strum"].pressed and st["strum_cd"] <= 0.0:
        st["strum"] = 0.0
        st["strum_cd"] = 0.36  # max < 3/s
        st["pluck"][:] = np.maximum(st["pluck"], 0.95)

    # Bare intro before the first drop lands (s.drops == 0)
    intro = (s.drops == 0)
    burst = float(np.clip(1.0 - st["open_burst"] / 12.0, 0.0, 1.0)) if not intro else 0.0
    act = (s.scene + s.drops) % 4 if not intro else -1
    sax_mode = (act == 2) or (not intro and h.held > 0.40)

    # Pre-drop hold-back: tighten slightly in the last 8 beats before an upcoming drop
    pre_hold = 0.55 + 0.45 * float(np.clip(s.togo / 8.0, 0.0, 1.0)) if s.togo < 8.0 else 1.0

    # Riff chord hits: clamp dark barre, slide two frets, lift off
    if h.note:
        st["note_i"] += 1
        if burst < 0.45:
            st["clamp"] = 1.0
        base_f = -0.52 + 0.88 * h.pitch
        st["fret"] = base_f
        st["fret_to"] = float(np.clip(base_f + 0.36 * (1 if st["note_i"] % 3 else -1), -0.82, 0.82))
        idx = st["note_i"] % 5
        st["pluck"][idx] = 1.0
        st["pluck"][(idx + 2) % 5] = max(st["pluck"][(idx + 2) % 5], 0.82)
        if sax_mode:
            st["bend_dir"] = 1.0 if (st["note_i"] % 2 == 0) else -1.0

    st["fret"] += (st["fret_to"] - st["fret"]) * (1.0 - np.exp(-beats / 0.22))
    if barre_held:
        st["clamp"] = min(1.0, st["clamp"] + beats * 5.0)
        st["fret"] = 0.65 * np.sin(st["clock"] * 1.1)
    else:
        st["clamp"] *= np.exp(-beats / 0.55)
    st["pluck"] *= np.exp(-beats / 0.48)

    # Sax bend: smooth sideways bow of all five strings
    want_bend = (0.34 * (0.45 + 0.55 * h.level) if sax_mode else 0.04 * h.level) * bend_k
    if intro:
        want_bend = 0.0
    st["bend_amt"] += (want_bend - st["bend_amt"]) * (1.0 - np.exp(-beats / 0.28))

    # --- Vectorized 5-string calculation (single pass, no 5x loop) -----------------------
    act_idx = st["act_idx"]
    u_eff = st["act_u"] - np.float32(st["bend_amt"] * st["bend_dir"]) * st["act_sin_bend"]
    nearest = np.clip(np.rint((u_eff + 0.92) * 2.5).astype(np.int32), 0, 4)
    d_str = np.abs(u_eff - STRINGS[nearest])
    plk = st["pluck"][nearest]

    # Visibility weight: front crisp; depth rails open up on drops and call/response scenes
    is_front = st["act_is_front"]
    if intro:
        string_w = np.float32(0.044 * sun_k)
        vis = is_front * np.float32(0.88 * max(alive, 0.35))
    else:
        side_w = 0.82 * burst
        if act == 1:
            side_w = max(side_w, 0.52 if (ear.beats // 4) % 2 else 0.0)
        elif act == 3:
            side_w = max(side_w, 0.36)
        string_w = np.float32((0.044 + 0.018 * ear.thump * s.drive + 0.042 * burst) * sun_k * pre_hold)
        vis = (is_front + np.float32(side_w) * (1.0 - is_front)) * np.float32((0.72 + 0.45 * burst) * alive * pre_hold)

    w_loc = string_w * (1.0 + 0.38 * plk)
    core = np.clip((w_loc - d_str) / (w_loc * 0.45 + 1e-4), 0.0, 1.0)

    # Strum sweep hits each string sequentially
    if st["strum"] < 1.3:
        strum_pos = np.float32(-1.05 + 2.35 * min(1.0, st["strum"] / 1.0))
        strum_hit = np.exp(-np.square((STRINGS[nearest] - strum_pos) * 3.6)).astype(np.float32)
    else:
        strum_hit = np.float32(0.0)

    lvl = 0.58 + 0.50 * plk + 0.70 * strum_hit + 0.22 * ear.thump * s.drive
    strings_gold = core * lvl
    hot_core = np.clip((w_loc * 0.42 - d_str) / (w_loc * 0.35 + 1e-4), 0.0, 1.0)
    strings_hot = hot_core * (plk * 0.75 + strum_hit * 0.85 + (0.65 * h.level if sax_mode else 0.0))

    # --- Dark barre clamp cutting across all 5 strings -----------------------------------
    barre_d = np.abs(st["act_v"] - np.float32(st["fret"]))
    clamp_amt = np.float32(st["clamp"] * (0.0 if burst > 0.65 else 1.0))
    barre_cut = np.clip((0.18 - barre_d) * 24.0, 0.0, 1.0) * clamp_amt
    barre_rim = np.clip((0.038 - np.abs(barre_d - 0.195)) * 42.0, 0.0, 1.0) * clamp_amt * (core > 0.05)

    clamped = 1.0 - 0.92 * barre_cut
    _paint(rgb, act_idx, c["gold"], strings_gold * clamped * vis)
    _paint(rgb, act_idx, c["brass"], (strings_hot * clamped * 0.65 + barre_rim * 1.10) * vis * np.float32(s.hero_light))

    # --- Tobacco sunburst, kick, bass, snare (band active after first drop) --------------
    if not intro:
        go = float(max(s.drive, 0.85 * burst)) * alive * pre_hold

        # Drop burst: full tobacco sunburst blooming wide across front + sides for 12 beats
        if burst > 0.02:
            reach = np.float32(0.20 + 1.90 * (1.0 - burst))
            shell_f = np.clip(1.0 - np.abs(st["fv_rad"] - reach) * 2.2, 0.0, 1.0)
            inner_f = np.clip(1.25 - st["fv_rad"] * 0.65, 0.0, 1.0) * np.float32(burst)
            outer_f = np.clip((st["fv_rad"] - 0.60) * 1.4, 0.0, 1.0) * np.float32(burst)
            _paint(rgb, st["front_void_idx"], c["amber"], (shell_f * 0.85 + inner_f * 0.80) * np.float32(alive * sun_k))
            _paint(rgb, st["front_void_idx"], c["mahogany"], outer_f * np.float32(0.95 * alive * sun_k))
            _paint(rgb, st["front_void_idx"], c["ivory"], shell_f * np.float32(burst * 0.85 * alive))
            # Side rails catch the open-chord mahogany-amber ring-out
            shell_d = np.clip(1.0 - np.abs(st["depth_rad"] - reach) * 2.0, 0.0, 1.0)
            _paint(rgb, st["depth_idx"], c["amber"], (shell_d * 0.70 + np.float32(0.45 * burst)) * np.float32(alive * sun_k))
            _paint(rgb, st["depth_idx"], c["mahogany"], np.full(st["depth_idx"].size, 0.55 * burst * alive * sun_k, np.float32))

        # Kick: expanding warm mahogany-amber sunburst ring on front face
        if st["kick"] < 0.85 and go > 0.15:
            k_rad = np.float32(0.28 + 1.55 * st["kick"])
            fade = np.float32(np.clip(1.0 - st["kick"] / 0.85, 0.0, 1.0) * go * sun_k)
            ring = np.clip(1.0 - np.abs(st["fv_rad"] - k_rad) * 4.5, 0.0, 1.0)
            rim = np.clip(1.0 - np.abs(st["fv_rad"] - (k_rad + 0.22)) * 4.5, 0.0, 1.0)
            _paint(rgb, st["front_void_idx"], c["amber"], ring * fade * 0.78)
            _paint(rgb, st["front_void_idx"], c["mahogany"], rim * fade * 0.85)

        # Bass: deep mahogany pulse along the front floor rail & lower front posts
        rumble = float(max(ear.rumble, bass.level * 0.80)) * go
        if rumble > 0.12:
            wave = 0.40 + 0.60 * np.square(np.sin(3.2 * st["low_x"] - 2.4 * st["clock"]))
            low_w = (0.85 * st["low_front"] + 0.35 * (1.0 - st["low_front"])) * np.float32(rumble)
            _paint(rgb, st["low_idx"], c["mahogany"], low_w * 0.85)
            _paint(rgb, st["low_idx"], c["amber"], low_w * wave * np.float32(0.45 * sun_k))
            post_low = np.clip((np.float32(-0.35 + 0.55 * rumble) - st["fpost_y"]) * 4.5, 0.0, 1.0)
            _paint(rgb, st["fpost_idx"], c["mahogany"], post_low * np.float32(rumble * 0.72))

        # Snare: crisp ivory pick-strike slashing diagonally across the front strings + 3 active corners
        if st["snare"] < 0.55 and go > 0.15:
            s_fade = np.float32(np.exp(-st["snare"] / 0.16) * go)
            slash_pos = np.float32(-0.95 + 2.20 * min(1.0, st["snare"] / 0.36))
            slash = np.clip(1.0 - np.abs(st["fv_v"] - slash_pos) * 6.5, 0.0, 1.0)
            _paint(rgb, st["front_void_idx"], c["ivory"], slash * s_fade * 0.95)
            _paint(rgb, st["fcorn_idx"], c["brass"], np.full(st["fcorn_idx"].size, float(s_fade) * 0.70, np.float32))

        # Sax break: warm brass glow bowing along the mid-section of the front posts
        if sax_mode and go > 0.15:
            apex = np.clip(1.0 - np.abs(st["fpost_v"]) * 1.9, 0.0, 1.0)
            _paint(rgb, st["fpost_idx"], c["brass"], apex * np.float32((0.45 + 0.65 * h.level) * go * 0.85))

        # Cowbell / tambourine ticks along top front rail
        if ear.air > 0.28 and go > 0.2:
            glint = ((st["top_grain"] + 0.31 * int(st["clock"] * 4)) % 1.0 < 0.07 * ear.air).astype(np.float32)
            _paint(rgb, st["top_idx"], c["ivory"], glint * np.float32(go * 0.80))

    # Pre-drop fade from Score
    rgb *= np.float32(s.light)

    # Hero pick glint right where the barre meets the active string on the front face
    if h.shine > 0.06:
        active_s = STRINGS[st["note_i"] % 5]
        pick = (
            np.clip(1.0 - np.abs(u_eff - active_s) * 9.0, 0.0, 1.0)
            * np.clip(1.0 - np.abs(st["act_v"] - np.float32(st["fret"])) * 4.5, 0.0, 1.0)
            * is_front
        )
        _paint(rgb, act_idx, c["ivory"], pick * np.float32(h.shine * alive * s.hero_light * (0.45 if intro else 0.95)))

    f.light("strum", c["brass"], 0.25 + 0.75 * max(0.0, 1.0 - st["strum"] / 1.5))
    f.light("barre", c["mahogany"], 0.25 + 0.75 * st["clamp"])
