"""1983, the night a conjuror hid the Statue of Liberty. On the crowd's front face two scaffold posts hold a wide
pale curtain that hoists inch by inch for ages while a verdigris figure with an amber torch stands behind it
and one phosphor-green radar sweep turns beneath on the floor, pinging a single bright green blip under her.
Before the drop the curtain reaches the top and the harbor darkens to a taut silhouette. At the drop the
curtain plummets to the floor: she is gone, the radar blip has vanished, and cold sky-blue searchlights
criss-cross the empty night where she stood, flaring ice-white where their beams cross. Later acts lock into
progressive searchlight grids and harbor mirrors before she finally returns—a yard to the left, on the front-
left scaffold post—in radiant verdigris with her torch blazing and the green radar blip locked beneath her.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "1983 - Eric Prydz Remix",
    "artist": "Paolo Mojo",
    "bpm": 126.0,
    "seconds": 721,
}
SWATCHES = {
    "verdigris": "#16dca8",
    "torch": "#ff9618",
    "curtain": "#d0e2ff",
    "radar": "#14ff4c",
    "beam": "#44aeff",
    "night": "#102c6e",
}
KNOBS = {
    "curtain": Knob(1.0, 0.2, 1.8),
    "beams": Knob(1.0, 0.3, 1.6),
}
PADS = {
    "vanish": Pad("fire", "beam"),
    "return": Pad("toggle", "verdigris"),
}


def _add(rgb, tone, mask, idx=None):
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        w = mask[lit].astype(np.float32)
        target = lit if idx is None else idx[lit]
        for k in range(3):
            rgb[target, k] += tone[k] * w


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Front face, scaffold posts, floor radar ring, top rail
    front = np.flatnonzero(z > 0.72)
    fx, fy = x[front].astype(np.float32), y[front].astype(np.float32)

    post_l = np.flatnonzero(at.post & (x < -0.55) & (z > 0.55))
    post_r = np.flatnonzero(at.post & (x > 0.55) & (z > 0.55))
    py_l = y[post_l].astype(np.float32)
    py_r = y[post_r].astype(np.float32)

    front_floor = np.flatnonzero((y < -0.78) & (z > 0.72))
    side_floor = np.flatnonzero((y < -0.78) & (z <= 0.72) & (z > -0.45))
    front_top = np.flatnonzero((y > 0.78) & (z > 0.72))
    side_top = np.flatnonzero((y > 0.78) & (z <= 0.72) & (z > -0.45))
    floor_all = np.flatnonzero(y < -0.78)
    floor_ang = at.around[floor_all].astype(np.float32)
    floor_x = x[floor_all].astype(np.float32)
    floor_z = z[floor_all].astype(np.float32)

    # Radar blip zones on the front floor: original spot (right-of-center x=+0.35) vs returned spot (a yard left x=-0.72)
    blip_orig = floor_all[(floor_z > 0.55) & (np.abs(floor_x - 0.35) < 0.22)]
    blip_left = floor_all[(floor_z > 0.55) & (np.abs(floor_x + 0.72) < 0.24)]

    # Statue of Liberty: original position on front-right post & upper-right front rail (x > 0.30)
    # Returned position: shifted a yard to the left on front-left post & upper-left corner!
    torch_orig = np.flatnonzero(np.linalg.norm(p - np.array([1.0, 1.0, 1.0], np.float32), axis=1) < 0.42)
    torch_left = np.flatnonzero(np.linalg.norm(p - np.array([-1.0, 1.0, 1.0], np.float32), axis=1) < 0.44)

    # Front corners for rigging accents
    front_corners = np.flatnonzero(at.corner & (z > 0.55))

    return {
        "hero": Hero("lead", 260, 680),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "x": x, "y": y, "z": z,
        "front": front, "fx": fx, "fy": fy,
        "post_l": post_l, "post_r": post_r, "py_l": py_l, "py_r": py_r,
        "front_floor": front_floor, "side_floor": side_floor,
        "front_top": front_top, "side_top": side_top,
        "floor_all": floor_all, "floor_ang": floor_ang,
        "blip_orig": blip_orig, "blip_left": blip_left,
        "torch_orig": torch_orig, "torch_left": torch_left,
        "front_corners": front_corners,
        # dynamic state
        "clock": 0.0,
        "radar_ang": 0.0,
        "blip_glow": 0.0,
        "curtain_h": -0.82,     # rises inch by inch from -0.82 up to +0.92 before drop
        "fall": 99.0,           # beats since drop (curtain plummets!)
        "vanished": 0.0,        # 0=curtain rising over statue, 1=empty night + crossing searchlights
        "kick_env": 0.0,
        "snap_env": 0.0,
        "bass": 0.0,
        "hero_hit": 0.0,
        "hero_y": 0.3,
        "hero_side": 0,
        "vanish_cool": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    dt = f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    k_curtain = f.knob["curtain"]
    k_beams = f.knob["beams"]

    if f.discontinuity:
        st.update(
            clock=0.0, radar_ang=0.0, blip_glow=0.0, curtain_h=-0.82,
            fall=99.0, vanished=0.0, kick_env=0.0, snap_env=0.0,
            bass=0.0, hero_hit=0.0, vanish_cool=9.0,
        )

    alive = min(1.0, 3.0 * f.energy + 0.05)
    st["clock"] += beats * way
    st["fall"] += beats
    st["vanish_cool"] += dt
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.16)))
    bass = st["bass"]

    raging = s.storm > 0.50 and s.drops > 0
    target_vanish = 1.0 if raging else 0.0
    st["vanished"] += (target_vanish - st["vanished"]) * (
        1.0 - np.exp(-beats / (0.14 if target_vanish > st["vanished"] else 2.5))
    )
    vanished = st["vanished"]

    # Determine act during drop/storm; Act 3 (or Return pad) brings her back a yard to the left!
    act = (s.scene + (2 if s.drops >= 2 else 0)) % 4
    returned = f.pad["return"].active or (raging and act == 3 and st["fall"] > 3.0)

    # Radar arm turns steadily around the floor square (1 full sweep every 8 beats)
    prev_ang = st["radar_ang"]
    st["radar_ang"] = (st["radar_ang"] + beats * 0.125 * way) % 1.0
    # Front-floor target angle (~0.21 for right-of-center original, ~0.34 for left returned spot)
    blip_ang = 0.34 if returned else 0.21
    # Ping the green blip when the radar sweep passes over her (ONLY if she's actually there!)
    she_is_there = (vanished < 0.5) or returned
    crossed = (prev_ang <= blip_ang < st["radar_ang"]) or (
        st["radar_ang"] < prev_ang and (blip_ang >= prev_ang or blip_ang < st["radar_ang"])
    )
    if crossed and she_is_there:
        st["blip_glow"] = 1.0
    st["blip_glow"] *= np.exp(-beats / 1.8)

    # Curtain slowly rises inch by inch during intro/build; plummets instantly at the drop!
    if raging or st["fall"] < 2.2:
        # Plummets from top to floor in 1.1 beats
        st["curtain_h"] = max(-1.05, 0.95 - 2.15 * min(1.0, st["fall"] / 1.1))
    else:
        if s.togo < 24.0:
            # Approaching drop: curtain finishes hoisting right to the top!
            goal_h = 0.95 - 0.85 * (s.togo / 24.0)
            st["curtain_h"] += (goal_h - st["curtain_h"]) * (1.0 - np.exp(-beats / 1.5))
        else:
            # Inch by inch upward hoist on every beat
            hoist_rate = (0.012 + 0.010 * s.drive) * k_curtain
            st["curtain_h"] = min(0.72, st["curtain_h"] + beats * hoist_rate)

    # Beat / kick / snare envelopes
    if ear.kick or (ear.beat and s.drive > 0.45):
        st["kick_env"] = 1.0
    st["kick_env"] *= np.exp(-beats / 0.58)
    if ear.snap:
        st["snap_env"] = 1.0
    st["snap_env"] *= np.exp(-beats / 0.45)

    # Drop or manual vanish pad
    pad_vanish = f.pad["vanish"].pressed and st["vanish_cool"] > 0.45
    if s.drop or pad_vanish:
        st["fall"] = 0.0
        st["kick_env"] = 1.0
        if s.drop:
            st["vanished"] = 1.0
        else:
            st["vanish_cool"] = 0.0

    # Hero: progressive synth lead/arp
    if h.note:
        st["hero_hit"] = 1.0
        st["hero_y"] = float(-0.75 + 1.55 * h.pitch)
        st["hero_side"] = 1 - st["hero_side"]
    st["hero_hit"] *= np.exp(-beats / 0.48)

    k_hit = st["kick_env"]
    s_hit = st["snap_env"]
    go = s.drive * alive
    ch = st["curtain_h"]
    # Hold the final 16 beats before the drop lean & dark so the searchlight drop explodes wider!
    build_hold = float(np.clip(0.30 + 0.70 * (s.togo / 16.0), 0.30, 1.0)) if (not raging and s.togo < 16.0) else 1.0

    # =========================================================================
    # 1. BEFORE THE VANISH: Two scaffold posts, rising pale curtain, verdigris Lady Liberty behind
    #    Targets ~16-22% lit, narrows/dims right before the drop!
    # =========================================================================
    stage_on = 1.0 - vanished
    if stage_on > 0.02:
        # Subtle midnight-blue scaffold rigging along both front posts (pulses slightly on kick)
        for p_idx, py in ((st["post_l"], st["py_l"]), (st["post_r"], st["py_r"])):
            rungs = (np.sin(py * 11.0) > 0.25).astype(np.float32)
            _add(rgb, c["night"], rungs * (0.36 + 0.30 * k_hit * go) * stage_on * alive * build_hold, p_idx)

        # Verdigris Statue of Liberty standing behind the curtain on the right scaffold post
        above_curtain_r = st["py_r"] > (ch - 0.06)
        _add(rgb, c["verdigris"], above_curtain_r * (0.56 + 0.24 * bass) * stage_on * alive * build_hold, st["post_r"])
        # Her raised amber torch flame at the top-right front corner (visible until curtain tops out)
        if ch < 0.88:
            flame = (0.64 + 0.30 * np.sin(st["clock"] * 3.1) ** 2 + 0.22 * h.level) * stage_on * alive * build_hold
            _add(rgb, c["torch"], np.full(len(st["torch_orig"]), flame, np.float32), st["torch_orig"])

        # The WIDE PALE CURTAIN hoisting inch by inch across the front face between the two scaffold posts!
        hem = np.clip(1.0 - np.abs(st["fy"] - ch) * 6.5, 0.0, 1.0)
        drape = ((st["fy"] < ch) & (st["fy"] > ch - 0.50)) * (0.26 + 0.18 * np.sin(st["fx"] * 9.0 + st["clock"] * 0.4))
        curt_w = (hem * (0.72 + 0.22 * s_hit) + drape * (0.38 + 0.20 * k_hit)) * stage_on * alive * build_hold * k_curtain
        rgb[st["front"]] *= (1.0 - 0.72 * np.clip(hem + drape, 0.0, 1.0) * stage_on)[:, None]
        _add(rgb, c["curtain"], curt_w, st["front"])

    # =========================================================================
    # 2. THE GREEN HARBOR RADAR SWEEP & BLIP TURNING BENEATH (on the floor square!)
    # =========================================================================
    # Sweep arm rotates smoothly round all 4 floor rails (narrow crisp phosphor line)
    ang_diff = (st["radar_ang"] - st["floor_ang"]) % 1.0
    arm = np.clip(1.0 - ang_diff * 11.0, 0.0, 1.0) * (ang_diff < 0.14)
    # Keep radar crisp on the floor even in empty night (showing nothing is there!)
    _add(rgb, c["radar"], arm * (0.55 if raging else 0.72) * alive * (1.0 if raging else build_hold), st["floor_all"])

    # The green radar blip itself — ONLY lights when she is there (pre-drop or after she returns on the left!)
    if she_is_there and st["blip_glow"] > 0.04:
        b_idx = st["blip_left"] if returned else st["blip_orig"]
        _add(rgb, c["radar"], np.full(len(b_idx), st["blip_glow"] * 1.25 * alive * (1.0 if raging else build_hold), np.float32), b_idx)

    # =========================================================================
    # 3. THE VANISH & CROSSING SEARCHLIGHTS (Drops & Storm — 4 distinct progressive acts!)
    #    Opens wide in cold sky-blue & ice-white (~38-50% lit, ~3x brighter than pre-drop build!)
    # =========================================================================
    if vanished > 0.02:
        # Curtain-drop streak plummeting to the front floor in the first 1.2 beats of the drop!
        if st["fall"] < 1.5:
            drop_hem = np.clip(1.0 - np.abs(st["fy"] - ch) * 5.0, 0.0, 1.0) * max(0.0, 1.0 - st["fall"] / 1.5)
            _add(rgb, c["curtain"], drop_hem * 1.35 * alive, st["front"])

        # --- Act 0: Empty Night & Twin Crossing Searchlights ---
        if act == 0 or st["fall"] < 4.0:
            # Two wide, bold sky-blue searchlight beams crossing across the front face & front-half sides!
            t = st["clock"] * 0.36
            front_zone = (st["z"] > -0.45).astype(np.float32)
            b1 = inside(slab(turned(st["xyz"], 0.24 * np.sin(t), 0.20, 0.65 * np.sin(t) + 0.50), 0.36 + 0.14 * k_hit), 0.05) * front_zone
            b2 = inside(slab(turned(st["xyz"], -0.24 * np.sin(t * 1.15), -0.18, -0.65 * np.cos(t * 0.9) - 0.50), 0.36 + 0.14 * bass), 0.05) * front_zone
            cross = b1 * b2
            _add(rgb, c["beam"], (b1 + b2 * (1.0 - 0.40 * b1)) * (0.95 + 0.35 * k_hit) * vanished * alive * k_beams)
            _add(rgb, c["curtain"], cross * (1.15 + 0.30 * k_hit) * vanished * alive * k_beams)
            # Searchlight sky-blue wash across front top & floor rails driven by kick & bass
            _add(rgb, c["beam"], np.full(len(st["front_floor"]), (0.48 + 0.48 * bass) * vanished * alive * k_beams, np.float32), st["front_floor"])
            _add(rgb, c["night"], np.full(len(st["side_floor"]), (0.55 + 0.45 * bass) * vanished * alive, np.float32), st["side_floor"])
            _add(rgb, c["beam"], np.full(len(st["front_top"]), (0.42 + 0.45 * k_hit) * vanished * alive * k_beams, np.float32), st["front_top"])
            if s_hit > 0.10:
                _add(rgb, c["curtain"], np.full(len(st["front_corners"]), s_hit * 1.05 * vanished * alive, np.float32), st["front_corners"])

        # --- Act 1: Progressive Searchlight Grid (8/16-beat rhythmic blocks) ---
        elif act == 1:
            step = ear.beats % 4
            block = (ear.beats // 8) % 2
            bolt_y = -0.95 + 2.15 * min(1.0, (1.0 - k_hit) * 1.45)
            for p_idx, py, is_r in ((st["post_l"], st["py_l"], False), (st["post_r"], st["py_r"], True)):
                active_p = True if block == 1 else (is_r == (step % 2 == 1))
                shaft = np.clip(1.0 - np.abs(py - bolt_y) * 1.6, 0.0, 1.0)
                if active_p:
                    _add(rgb, c["beam"], (0.62 + 0.65 * shaft) * (0.85 + 0.32 * k_hit) * vanished * alive * k_beams, p_idx)
                    _add(rgb, c["curtain"], shaft * 0.65 * vanished * alive * k_beams, p_idx)
                else:
                    _add(rgb, c["night"], np.full(len(p_idx), 0.72 * vanished * alive, np.float32), p_idx)
            # Sweeping overhead searchlight bar across front top & side top rails
            sweep_x = np.sin(st["clock"] * 0.85) * 0.85
            top_beam = np.clip(1.0 - np.abs(st["x"][st["front_top"]] - sweep_x) * 1.4, 0.0, 1.0)
            _add(rgb, c["curtain"], top_beam * (0.90 + 0.35 * s_hit) * vanished * alive * k_beams, st["front_top"])
            _add(rgb, c["beam"], np.full(len(st["side_top"]), (0.50 + 0.40 * k_hit) * vanished * alive * k_beams, np.float32), st["side_top"])
            _add(rgb, c["beam"], np.full(len(st["front_floor"]), (0.55 + 0.48 * bass) * vanished * alive * k_beams, np.float32), st["front_floor"])
            hat = max(0.0, 1.0 - abs(f.audio.beat - 0.5) * 4.5) * min(1.0, 2.5 * ear.air)
            if hat > 0.08 or s_hit > 0.10:
                _add(rgb, c["curtain"], np.full(len(st["front_corners"]), max(hat * 0.85, s_hit * 0.95) * vanished * alive, np.float32), st["front_corners"])

        # --- Act 2: Harbor Night Mirror + Ghostly Foreshadowing on the Left ---
        elif act == 2:
            t = st["clock"] * 0.42
            front_zone = (st["z"] > -0.45).astype(np.float32)
            q_heli = turned(st["xyz"], t, 0.38, 0.55)
            heli = inside(slab(q_heli, 0.38 + 0.14 * k_hit), 0.05) * front_zone
            _add(rgb, c["beam"], heli * (0.95 + 0.32 * k_hit) * vanished * alive * k_beams)
            _add(rgb, c["curtain"], inside(slab(q_heli, 0.14), 0.04) * front_zone * 0.75 * vanished * alive)
            wave = 0.50 + 0.50 * np.sin(st["x"][st["front_floor"]] * 4.5 - st["clock"] * 1.6)
            _add(rgb, c["night"], wave * (0.75 + 0.40 * bass) * vanished * alive, st["front_floor"])
            _add(rgb, c["beam"], wave * (0.55 + 0.45 * bass) * vanished * alive, st["front_floor"])
            if s_hit > 0.08:
                _add(rgb, c["verdigris"], np.full(len(st["post_l"]), s_hit * 0.95 * vanished * alive, np.float32), st["post_l"])

        # --- Act 3: THE RETURN — She reappears a yard to the left, searchlights converging on her! ---
        else:
            t = st["clock"] * 0.30
            front_zone = (st["z"] > -0.45).astype(np.float32)
            spot = inside(slab(turned(st["xyz"], 0.20 * np.sin(t), 0.18, 0.58, at=(-0.85, 0.0, 0.95)), 0.36 + 0.12 * k_hit), 0.05) * front_zone
            _add(rgb, c["beam"], spot * (0.90 + 0.35 * k_hit) * vanished * alive * k_beams)
            _add(rgb, c["beam"], np.full(len(st["front_floor"]), (0.55 + 0.42 * bass) * vanished * alive * k_beams, np.float32), st["front_floor"])
            _add(rgb, c["curtain"], np.full(len(st["front_top"]), (0.35 + 0.65 * s_hit) * vanished * alive, np.float32), st["front_top"])

    # --- SHE RETURNS A YARD TO THE LEFT (Act 3 or Return pad active!) ---
    if returned:
        _add(rgb, c["verdigris"], np.full(len(st["post_l"]), (1.05 + 0.30 * k_hit) * alive, np.float32), st["post_l"])
        left_crown = st["x"][st["front_top"]] < -0.15
        _add(rgb, c["verdigris"], left_crown * (0.65 + 0.30 * bass) * alive, st["front_top"])
        flame = (0.98 + 0.35 * np.sin(st["clock"] * 3.8) ** 2 + 0.25 * h.level) * alive
        _add(rgb, c["torch"], np.full(len(st["torch_left"]), flame, np.float32), st["torch_left"])

    # Apply pre-drop Score fade (hero spotlight/torch stays on top!)
    rgb *= (1.0 - 0.24 * h.shine * (0.30 if raging else 0.65)) * s.light

    # =========================================================================
    # 4. HERO: Soaring Progressive Arp — Torch Beacon before vanish, Searchlight Spot after!
    # =========================================================================
    hero_pow = max(st["hero_hit"], 0.55 * h.level if h.on else 0.0)
    if hero_pow > 0.04:
        bright = hero_pow * s.hero_light * alive
        if vanished > 0.5:
            # Crisp searchlight spot leaping along the front posts & front top rail note-for-note
            p_idx, py = (st["post_l"], st["py_l"]) if (returned or st["hero_side"] == 0) else (st["post_r"], st["py_r"])
            spot_m = np.clip(1.0 - np.abs(py - st["hero_y"]) * 2.8, 0.0, 1.0)
            col = c["verdigris"] if returned else c["curtain"]
            _add(rgb, col, spot_m * bright * 1.15 * k_beams, p_idx)
            _add(rgb, c["beam"], np.clip(1.0 - np.abs(py - st["hero_y"]) * 1.6, 0.0, 1.0) * bright * 0.65 * k_beams, p_idx)
        else:
            # Warm torch & verdigris shimmer climbing behind the rising curtain on the front-right post
            spot_m = np.clip(1.0 - np.abs(st["py_r"] - st["hero_y"]) * 3.0, 0.0, 1.0)
            _add(rgb, c["torch"], spot_m * bright * 1.10, st["post_r"])
            _add(rgb, c["verdigris"], np.clip(1.0 - np.abs(st["py_r"] - st["hero_y"]) * 1.8, 0.0, 1.0) * bright * 0.55, st["post_r"])

    # Pad lights
    f.light("vanish", c["beam"], 0.25 + 0.75 * max(0.0, 1.0 - st["fall"] / 2.5))
    f.light("return", c["verdigris"], 0.25 + 0.75 * (1.0 if returned else 0.0))
