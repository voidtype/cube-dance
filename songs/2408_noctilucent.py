"""Noctilucent cloud, the last light of a summer night. Thin electric-silver ripples hang from the highest edges, lit by
a sun that went down hours ago. Under their hem the posts are solid dark, and an amber line on the floor is all that's
left of the day.

Each kick drags the hem of the cloud down the posts and it springs back up. A snare sends a white glint across the
ripples, from the left, then from the right. The bass stretches the amber horizon out from the middle. Every note of
the synth drops into the cloud and spreads through it as a ring. At the drop the dark rises from the floor like a blind,
squeezes the ripples into one wire-thin line at the top, the line flares, and the cloud pours back down. The next drop
does it upside down: the cloud is pressed onto the horizon and the sun flares instead.
"""
from types import SimpleNamespace

import numpy as np

from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "The End Of You Too", "artist": "Metronomy", "bpm": 129.74, "seconds": 223}
SWATCHES = {"silver": "#9fd4ff", "electric": "#2f7dff", "ice": "#f2fbff", "amber": "#ff7a12", "rose": "#ff2d4a"}


def setup(cube):
    all_ = Place(cube)
    # The far side stays night: only the front and the edges running back from it are drawn. A post is one place, so
    # that its strips carry the same bars and a ripple reads from far away
    here = np.flatnonzero(all_.z > -.8)
    x, y, z = (np.asarray(v[here], np.float32) for v in (all_.x, all_.y, all_.z))
    stand = np.asarray(cube.posts)[here] | (np.abs(y) < .8) & (np.abs(x) > .8) & (np.abs(z) > .8)
    x, z = np.where(stand, np.sign(x), x), np.where(stand, np.sign(z), z)
    p = SimpleNamespace(n=len(here), here=here, x=x, y=y, z=z, post=stand)
    depth = np.where(p.z > .8, 1.0, .6).astype(np.float32)
    seeds = np.array([(x, 1.0, 1.0) for x in np.linspace(-.9, .9, 7)], np.float32)
    spread = np.stack([np.sqrt((p.x - x) ** 2 + (p.y - y) ** 2 + .5 * (p.z - z) ** 2) for x, y, z in seeds], 1)
    return {"hero": Hero("lead", 330, 1200), "score": Score(), "at": p, "depth": depth, "spread": spread,
            "low": np.abs(p.y + 1) < .13, "flow": 0.0, "tug": 0.0, "hem": .3, "glints": [], "rings": [], "side": 1,
            "sun": 0.0, "mix": np.array([1.0, 0, 0, 0])}


def render(f, out):
    st, c = f.state, f.colour
    h, p = st["hero"], st["at"]
    rgb = np.zeros((p.n, 3), np.float32)
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["glints"].clear(), st["rings"].clear()
    way = -1 if f.reverse else 1
    alive = min(1.0, 4 * f.energy)
    drive = s.drive

    # --- what's heard -------------------------------------------------------------------
    if ear.kick:
        st["tug"] = 1.0
    st["tug"] *= np.exp(-beats / .45)
    if ear.snap and drive > .4 and (not st["glints"] or st["glints"][-1][0] > .45):
        st["side"] = -st["side"]
        st["glints"] = st["glints"][-2:] + [[0.0, st["side"]]]
    if h.note and (not st["rings"] or st["rings"][-1][0] > .22):
        st["rings"] = st["rings"][-4:] + [[0.0, int(np.clip(h.pitch * 7, 0, 6))]]
    st["sun"] += (ear.rumble - st["sun"]) * (1 - np.exp(-beats / .15))

    # --- the cloud ------------------------------------------------------------------------
    st["flow"] += way * beats * (.10 + .22 * drive)
    t = st["flow"]
    rest = .38 - .85 * drive
    st["hem"] += (rest - st["hem"]) * (1 - np.exp(-beats / 2.0))
    swell = .16 * np.sin(2.2 * p.x + 1.9 * t) + .09 * np.sin(4.1 * p.x - 2 * p.z - 2.7 * t)
    hem = st["hem"] - .42 * st["tug"] * drive + swell

    # The ripples lie another way every eight bars, melting from one to the next
    goal = np.zeros(4)
    goal[s.scene % 4 if drive > .4 else 0] = 1.0
    st["mix"] += (goal - st["mix"]) * (1 - np.exp(-beats / 1.0))
    m = [float(v) for v in st["mix"]]
    lie = (m[0] * (.55 * np.sin(1.9 * p.x + t) + .4 * p.z)                 # level, with a slow roll
           + m[1] * (1.7 * p.x + .5 * p.z)                                 # slanting
           + m[2] * (1.9 * np.abs(p.x) - .5 * p.z)                         # herringbone
           + m[3] * (1.3 * p.x * p.x + 1.1 * np.sin(1.4 * p.z - t)))       # arched over the lost sun

    # The blind: a drop squeezes the cloud flat, then lets it go
    squeeze, falling = 0.0, s.drops % 2 == 0
    if s.since < 5:
        squeeze = np.clip(s.since / .9, 0, 1) ** 1.6 if s.since < 1.3 else np.clip(1 - (s.since - 1.3) / 2.2, 0, 1) ** 1.5
    height = p.y
    if s.since < 5:
        room = 2.12 * (1 - squeeze) + .13
        if falling:
            shut, height = p.y > -1.05 + room, (p.y + 1) / room * 2 - 1
        else:
            shut, height = p.y < 1.05 - room, 1 - (1 - p.y) / room * 2
        hem = np.full(p.n, -1.3, np.float32)
    line = (1.55 * height + lie * (1 - .8 * squeeze) - 1.9 * t) % 1.0
    thin = .25 + .08 * drive + .30 * np.exp(-s.since / 2.5)
    ripple = np.clip((thin / 2 - np.abs(line - .5)) * 14, 0, 1)
    under = np.clip((p.y - hem) * 9, 0, 1)
    fade = np.clip(.55 + .55 * (p.y - hem), .45, 1)
    glow = ripple * under * fade * (.50 + .38 * drive + .35 * st["tug"] * drive)
    crest = np.clip((.07 - np.abs(line - .5)) * 20, 0, 1)
    tone = c["electric"] + (c["silver"] - c["electric"]) * np.clip(.12 + .38 * p.y + .4 * crest, 0, 1)[:, None]

    # White glints cross the front, and leave thick bright ripples behind for a moment
    white = np.zeros(p.n, np.float32)
    for g in st["glints"]:
        g[0] += beats
        behind = (g[0] * 2.6 - 1.15) - p.x * g[1]
        white = np.maximum(white, np.where(behind > 0, np.clip(1 - behind / .75, 0, 1), 0))
    st["glints"] = [g for g in st["glints"] if g[0] < 1.3]
    glow = glow * (1 + 1.1 * white)
    tone = tone + (c["ice"] - tone) * (.85 * white)[:, None]

    keep = 1.0
    if s.since < 5:
        keep = np.where(shut, 0.0, 1.0)
        glow = glow * (1 + 1.2 * np.exp(-s.since / 1.2))
    world = tone * (glow * keep * st["depth"] * alive * (1 - .25 * h.shine))[:, None]

    # The horizon, on the floor: amber, as long as the bass is strong
    far = np.abs(p.x) * (p.z > .8) + (1.0 + (1 - p.z) / 2) * (p.z <= .8)
    reach = .18 + 1.35 * st["sun"] * (.35 + .65 * drive)
    day = st["low"] * np.clip((reach - far) * 10, 0, 1) * (.30 + .75 * st["sun"])
    warm = c["amber"] + (c["rose"] - c["amber"]) * np.clip(far / 1.4, 0, 1)[:, None]
    world += warm * (day * alive * (keep if s.since < 5 and not falling else 1.0))[:, None]
    rgb += world * s.light

    # --- the wire at its thinnest, and its flare --------------------------------------------
    if .55 < s.since < 5:
        edge = -.93 if falling else .93
        wire = (p.y < edge) if falling else (p.y > edge)
        flare = np.clip((s.since - .55) / .35, 0, 1) * np.exp(-max(0.0, s.since - .95) / 1.1)
        hot = c["amber"] * .7 + c["ice"] * .4 if falling else c["ice"]
        rgb += hot * (wire * flare * 1.5)[:, None]
        # it burns down (or up) the front posts as it goes
        lick = p.post & (np.abs(p.y - edge) < .8 * flare)
        rgb += hot * (lick * flare * .8 * st["depth"])[:, None]

    # --- the synth: rings through the cloud ---------------------------------------------------
    for r in st["rings"]:
        r[0] += beats
        gap = np.abs(st["spread"][:, r[1]] - (.12 + 1.25 * r[0]))
        ring = np.clip(1.6 - gap / .075, 0, 1) * np.clip(1.25 - r[0] / 1.5, 0, 1)
        rgb += c["ice"] * (ring * st["depth"] * alive * s.hero_light * 1.15)[:, None]
    st["rings"] = [r for r in st["rings"] if r[0] < 1.85]
    out[p.here] += rgb
