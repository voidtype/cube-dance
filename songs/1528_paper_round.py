"""The paper round at dawn: a single white bike lamp pedals the bottom ring past sleeping slate-blue
houses and lobs a rolled white newspaper in an arc at each step—thud—lighting each porch warm apricot.
Every soaring synth note streaks like a thrown paper across the front eaves; kicks push the bike and
lob fresh papers up the front posts, snares snap white paper arcs across the front rails, and bass
warms the glowing doorways. Cresting the hill before a drop the street hushes; at the drop it's the
downhill street, papers flying both sides at once and the golden morning sun rising in every doorway."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Rise and Shine",
    "artist": "Netsky",
    "bpm": 175.0,
    "seconds": 289,
}
SWATCHES = {
    "slate": "#18428e",
    "dawn": "#2a7ee0",
    "paper": "#f5f8ff",
    "apricot": "#ff7018",
    "sunrise": "#ffb422",
}
KNOBS = {
    "pace": Knob(1.0, 0.3, 1.8),
    "dawn": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "throw": Pad("fire", "paper"),
    "sunrise": Pad("hold", "sunrise"),
}

# Four house posts: 0=front-right, 1=front-left, 2=back-right, 3=back-left
HOUSE_XZ = ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))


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

    # Distance around the bottom square ring [0..1)
    bot_idx = np.flatnonzero(cube.rails & (y < -0.72))
    bx, bz = x[bot_idx], z[bot_idx]
    front_b = bz > 0.72
    back_b = bz < -0.72
    right_b = (bx > 0.72) & ~front_b & ~back_b
    bot_u = np.where(
        front_b, (bx + 1.0) * 0.125,
        np.where(
            right_b, 0.25 + (1.0 - bz) * 0.125,
            np.where(back_b, 0.50 + (1.0 - bx) * 0.125, 0.75 + (bz + 1.0) * 0.125),
        ),
    ).astype(np.float32)

    # Four houses (strictly the vertical posts + corner thresholds, keeping roofs separate & crisp)
    houses = []
    for hx, hz in HOUSE_XZ:
        near = np.flatnonzero((np.abs(x - hx) < 0.28) & (np.abs(z - hz) < 0.28))
        hy = ((y[near] + 1.0) * 0.5).astype(np.float32)
        houses.append((near, hy))

    front_top = np.flatnonzero(cube.rails & (y > 0.75) & (z > 0.75))
    front_bot = np.flatnonzero(cube.rails & (y < -0.75) & (z > 0.75))
    side_top = np.flatnonzero(cube.rails & (y > 0.75) & (np.abs(z) < 0.72))
    front_posts = np.flatnonzero(at.post & (z > 0.72))
    all_posts = np.flatnonzero(at.post)
    front_mask = np.where(z > 0.55, 1.0, np.where(z > -0.55, 0.55, 0.28)).astype(np.float32)

    return {
        "hero": Hero("lead", 620, 1400),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "bot_idx": bot_idx,
        "bot_u": bot_u,
        "houses": houses,
        "front_top": front_top,
        "front_bot": front_bot,
        "side_top": side_top,
        "front_posts": front_posts,
        "all_posts": all_posts,
        "front_mask": front_mask,
        "clock": 0.0,
        "bike": 0.08,
        "lurch": 0.0,
        "papers": [],
        "porch": np.zeros(4, np.float32),
        "next_h": 0,
        "kick": 9.0,
        "snap": 9.0,
        "bass": 0.0,
        "lead_age": 9.0,
        "lead_p": 0.5,
        "lead_dir": 1,
        "downhill": 0.0,
        "crest": 99.0,
        "pre_dim": 1.0,
        "count": 0,
    }


def lob_paper(st, house_idx, speed=1.35):
    """Lob a rolled white paper toward one house porch."""
    st["papers"] = st["papers"][-7:] + [[house_idx, 0.0, speed]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span

    if f.discontinuity:
        st["papers"].clear()
        st["porch"][:] = 0.0
        st.update(
            clock=0.0, bike=0.08, lurch=0.0, kick=9.0, snap=9.0, bass=0.0,
            lead_age=9.0, downhill=0.0, crest=99.0, pre_dim=1.0, count=0,
        )

    way_dir = 0 if f.freeze else (-1 if f.reverse else 1)
    pace_k = float(f.knob["pace"])
    dawn_k = float(f.knob["dawn"])
    sun_held = f.pad["sunrise"].held
    st["clock"] += beats * way_dir
    alive = min(1.0, 3.8 * f.energy)

    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.15)))
    st["lead_age"] += beats
    if h.note:
        st["lead_age"] = 0.0
        st["lead_p"] = h.pitch
        st["lead_dir"] *= -1

    raging = s.storm > 0.45 and s.drops > 0
    if s.drop:
        st["crest"] = 0.0
        st["downhill"] = 1.0
        st["porch"][:] = 1.0
        lob_paper(st, 0, 1.8)
        lob_paper(st, 1, 1.8)
    st["crest"] += beats

    if f.pad["throw"].pressed:
        lob_paper(st, 0, 1.6)
        lob_paper(st, 1, 1.6)

    pre_hill = (not raging) and (s.togo < 10.0) and (s.since > 16.0)
    if pre_hill:
        cresting = float(np.clip((10.0 - s.togo) / 9.0, 0.0, 1.0))
        want_dim = 0.68 - 0.34 * cresting
    else:
        want_dim = 1.0
    st["pre_dim"] += (want_dim - st["pre_dim"]) * (1.0 - np.exp(-beats / (0.25 if want_dim < st["pre_dim"] else 0.12)))

    want_down = 1.0 if raging else 0.0
    st["downhill"] += (want_down - st["downhill"]) * (1.0 - np.exp(-beats / (0.14 if want_down > st["downhill"] else 2.6)))
    down = st["downhill"]
    sun_boost = min(1.0, down + (0.75 if sun_held else 0.0))

    if ear.beat:
        st["count"] += 1
        st["lurch"] += 0.025 * (1.0 + 0.6 * down)
        if raging:
            lob_paper(st, 0, 1.75 * pace_k)
            lob_paper(st, 1, 1.75 * pace_k)
            if st["count"] % 2 == 0:
                lob_paper(st, 2 + (st["count"] // 2 % 2), 1.55 * pace_k)
        elif not pre_hill and (s.drive > 0.35 or st["count"] % 2 == 0):
            order = (0, 1, 0, 2, 1, 3)
            target_h = order[st["next_h"] % len(order)]
            st["next_h"] += 1
            lob_paper(st, target_h, (1.15 + 0.35 * s.drive) * pace_k)

    step_lurch = st["lurch"] * (1.0 - np.exp(-beats / 0.16))
    st["lurch"] -= step_lurch
    bike_speed = (0.065 + 0.055 * s.drive + 0.085 * down) * pace_k
    st["bike"] = (st["bike"] + way_dir * (beats * bike_speed + step_lurch)) % 1.0

    st["porch"] *= np.exp(-beats / (3.0 if not raging else 2.0))
    kept = []
    for p_item in st["papers"]:
        p_item[1] += beats * p_item[2]
        if p_item[1] >= 1.0:
            st["porch"][p_item[0]] = 1.0
        else:
            kept.append(p_item)
    st["papers"] = kept

    x, y, z = st["x"], st["y"], st["z"]
    drive = s.drive
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2

    # --- 1. SLEEPING SLATE-BLUE HOUSES (crisp cool pre-dawn eaves, strictly on front & upper tips)
    cool = 1.0 - 0.65 * sun_boost
    if cool > 0.05 and alive > 0.04:
        ft = st["front_top"]
        # Broken into two sleeping rooflines flanking the front eaves (leaves center dark for thrown papers!)
        roof = np.clip((np.abs(x[ft]) - 0.25) * 8.0, 0.0, 1.0)
        paint(rgb, c["slate"], roof * (0.48 + 0.24 * drive) * cool * alive * st["pre_dim"], ft)
        fp = st["front_posts"]
        eave = np.clip((y[fp] - 0.42) * 5.0, 0.0, 1.0)
        paint(rgb, c["slate"], eave * (0.44 + 0.20 * drive) * cool * alive * st["pre_dim"], fp)

    # --- 2. WARM APRICOT PORCHES & RISING MORNING SUN IN EVERY DOORWAY ---------------------------
    for h_i, (h_idx, hy) in enumerate(st["houses"]):
        is_front = h_i < 2
        glow = float(st["porch"][h_i])
        # Before drop: warm apricot porch light wakes up on lower half of the house when a paper hits!
        if glow > 0.04 and down < 0.85:
            door = np.clip((0.46 - hy) * 12.0, 0.0, 1.0) * np.clip((hy - 0.04) * 16.0, 0.0, 1.0)
            w_h = 1.0 if is_front else 0.48
            paint(rgb, c["apricot"], door * glow * (0.72 + 0.24 * drive) * dawn_k * (1.0 - 0.6 * down) * alive * st["pre_dim"] * w_h, h_idx)

        # Downhill drop: rich saturated apricot-to-sunrise climbs cleanly up the doorways,
        # leaving crisp blue dawn eaves above so flying white papers stand out!
        if sun_boost > 0.03:
            if act == 1:
                alt = 0.72 if ((st["count"] // 4 + h_i) % 2 == 0) else 0.34
                sun_h = alt + 0.10 * st["bass"]
            elif act == 2:
                sun_h = 0.44 + 0.28 * (0.5 + 0.5 * np.sin(st["clock"] * 0.35)) + 0.10 * ear.thump
            else:
                sun_h = (0.58 if is_front else 0.40) + (0.08 if second else 0.0) + 0.12 * st["bass"]
            sun_h = min(0.80, sun_h * (0.75 + 0.25 * dawn_k))
            w_h = 1.0 if is_front else 0.65
            in_door = np.clip((sun_h - hy) * 14.0, 0.0, 1.0)
            core_gold = np.clip((sun_h - 0.26 - hy) * 12.0, 0.0, 1.0)
            # Crisp dawn-blue roof corner perched above the doorway (preserves blue vs apricot contrast!)
            eave_blue = np.clip((hy - 0.86) * 16.0, 0.0, 1.0)
            p_sun = sun_boost * alive * w_h * (0.70 + 0.26 * ear.thump)
            paint(rgb, c["apricot"], in_door * (1.0 - 0.65 * core_gold) * p_sun * 0.92, h_idx)
            paint(rgb, c["sunrise"], core_gold * p_sun * 0.82, h_idx)
            paint(rgb, c["dawn"], eave_blue * 0.82 * sun_boost * alive * w_h, h_idx)

    # --- 3. THE DOWNHILL SUNRISE CREST & MORNING SKY --------------------------------------------
    if st["crest"] < 3.2:
        rise_y = -1.15 + 1.25 * st["crest"]
        band = np.clip((0.30 - np.abs(y - rise_y)) * 14.0, 0.0, 1.0)
        fade_c = float(np.clip((3.2 - st["crest"]) / 1.3, 0.0, 1.0))
        paint(rgb, c["sunrise"], band * 0.92 * fade_c * alive * st["front_mask"])
        paint(rgb, c["apricot"], np.clip((0.46 - np.abs(y - rise_y)) * 10.0, 0.0, 1.0) * (1.0 - band) * 0.65 * fade_c * alive * st["front_mask"])

    if sun_boost > 0.04:
        # Compact golden sunrise arc centered on the front top rail, with dark sky & blue corners flanking it
        ft = st["front_top"]
        sun_span = (0.30 + 0.26 * st["bass"] + 0.10 * ear.thump) * (1.12 if second else 1.0)
        arch = np.clip((sun_span - np.abs(x[ft])) * 12.0, 0.0, 1.0)
        paint(rgb, c["sunrise"], arch * (0.65 + 0.28 * ear.thump) * sun_boost * dawn_k * alive, ft)
        if act == 2 or second:
            st_r = st["side_top"]
            rush = (z[st_r] * 1.4 - st["clock"] * 0.90) % 1.0
            streak = np.clip((0.14 - np.abs(rush - 0.5)) * 20.0, 0.0, 1.0)
            paint(rgb, c["dawn"], streak * 0.72 * sun_boost * alive, st_r)

    # --- 4. THE BIKE LAMP PEDALLING THE BOTTOM RING ----------------------------------------------
    bi = st["bot_idx"]
    bu = st["bot_u"]
    lamps = (st["bike"],) if not (raging and (act == 3 or second)) else (st["bike"], (st["bike"] + 0.5) % 1.0)
    for pos in lamps:
        diff = (bu - pos + 0.5) % 1.0 - 0.5
        lamp_core = np.clip((0.032 - np.abs(diff)) * 60.0, 0.0, 1.0)
        ahead = diff * (1.0 if way_dir >= 0 else -1.0)
        beam = np.clip(ahead * 30.0, 0.0, 1.0) * np.clip(1.0 - ahead / 0.13, 0.0, 1.0)
        lp = (0.76 + 0.22 * ear.thump) * alive * (1.0 if raging else st["pre_dim"])
        paint(rgb, c["paper"], lamp_core * 1.10 * lp, bi)
        paint(rgb, c["sunrise"] if raging else c["dawn"], beam * 0.70 * lp, bi)

    # --- 5. FLYING ROLLED WHITE NEWSPAPERS (crisp arcs flying high above the porches!) -----------
    for h_idx_i, prog, _spd in st["papers"]:
        h_leds, hy = st["houses"][h_idx_i]
        # High crisp arc peaking near the blue eaves (0.85) before dropping *thud* onto the porch (0.30)
        arc_y = 4.0 * prog * (1.0 - prog) * 0.76 + prog * 0.26
        slug = np.clip((0.095 - np.abs(hy - arc_y)) * 30.0, 0.0, 1.0)
        tail = np.clip((arc_y - hy) * 16.0, 0.0, 1.0) * np.clip(1.0 - (arc_y - hy) / 0.16, 0.0, 1.0)
        w_p = 1.0 if h_idx_i < 2 else 0.55
        paint(rgb, c["paper"], slug * 1.10 * alive * w_p * (1.0 if raging else st["pre_dim"]), h_leds)
        paint(rgb, c["dawn"], tail * 0.48 * alive * w_p * (1.0 if raging else st["pre_dim"]), h_leds)

    # --- 6. DRUMS & BASS (punchy downhill energy whenever s.drive is high!) ----------------------
    go = drive * alive * st["pre_dim"]
    if go > 0.08:
        # Snare: crisp rolled white newspapers flying outward BOTH sides across front bottom & top rails!
        if st["snap"] < 0.80:
            fade_sn = float(np.clip(1.0 - st["snap"] / 0.80, 0.0, 1.0))
            fb = st["front_bot"]
            sp = np.abs(x[fb]) - st["snap"] * 1.50
            fly = np.clip((0.12 - np.abs(sp)) * 26.0, 0.0, 1.0) * fade_sn
            paint(rgb, c["paper"], fly * 0.95 * go, fb)
            if raging:
                ft = st["front_top"]
                sp2 = np.abs(x[ft]) - st["snap"] * 1.50
                fly2 = np.clip((0.13 - np.abs(sp2)) * 26.0, 0.0, 1.0) * fade_sn
                paint(rgb, c["paper"], fly2 * 0.92 * go, ft)

        # Bass: warm apricot road reflection breathing across the center of the front bottom rail
        fb = st["front_bot"]
        half_w = 0.16 + 0.42 * st["bass"]
        road = np.clip((half_w - np.abs(x[fb])) * 14.0, 0.0, 1.0)
        paint(rgb, c["apricot"] if not raging else c["sunrise"], road * (0.36 + 0.50 * st["bass"]) * go, fb)

        # Kick in drop: golden sunrise pulse shoots UP both front posts
        if raging and st["kick"] < 0.90:
            p_idx = st["all_posts"] if act == 3 else st["front_posts"]
            py = (y[p_idx] + 1.0) * 0.5
            gap = 2.1 * st["kick"] - py
            bolt = np.clip(gap * 18.0, 0.0, 1.0) * np.clip(1.0 - gap / 0.24, 0.0, 1.0)
            paint(rgb, c["sunrise"], bolt * 0.80 * go, p_idx)

    # Dim world slightly for Netsky's bright synth lead, then apply Score blackout
    rgb *= (1.0 - 0.28 * h.shine * (1.0 - 0.4 * down)) * s.light

    # --- 7. HERO: NETSKY'S SOARING LEAD RIFF (crisp paper-white streak across front top rail) ----
    l_env = max(h.level * 0.85 if h.on else 0.0, float(np.exp(-st["lead_age"] / 0.60)) * 0.92)
    if l_env > 0.14 and alive > 0.05:
        ft = st["front_top"]
        nx = (-0.75 + 1.50 * st["lead_p"]) * st["lead_dir"]
        bar = np.clip((0.18 + 0.08 * l_env - np.abs(x[ft] - nx)) * 22.0, 0.0, 1.0)
        core = np.clip((0.08 - np.abs(x[ft] - nx)) * 34.0, 0.0, 1.0)
        hp = l_env * alive * s.hero_light * (0.85 + 0.18 * down)
        paint(rgb, c["sunrise"], bar * hp * 0.78, ft)
        paint(rgb, c["paper"], core * hp * 1.00, ft)
        fp = st["front_posts"]
        on_side = (x[fp] * (1.0 if nx >= 0 else -1.0) > 0.0).astype(np.float32)
        ny = -0.35 + 1.15 * st["lead_p"]
        p_note = np.clip((0.15 - np.abs(y[fp] - ny)) * 24.0, 0.0, 1.0) * on_side
        paint(rgb, c["paper"], p_note * hp * 0.85, fp)
