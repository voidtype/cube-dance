"""A cable-stayed bridge losing its stays. A bone-white tower stands on one front post, with a fan of steel-blue
stays strung from its head, each a hard mark where it crosses the frame. They hum with the bass and take the load
of every kick. One line has come loose: it hangs taut along the roof, drops just before the snare and slaps the
deck flat and orange, then lashes back up in a long S. Every eight bars the tower changes sides and the lash turns:
down on the deck, sideways on the far post, two at once from above and below, or the whole fan going stay by stay.
In a breakdown a single line is left, fraying to a hot thread.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "6273449_Whip_Slap_Original_Mix", "artist": "", "bpm": 174, "seconds": 231}
SWATCHES = {"bone": "#fff1d6", "steel": "#2f7dff", "hot": "#ff5a08", "thread": "#ff9a3c"}
STAYS = 8


def setup(cube):
    at = Place(cube)
    faces = []
    for front in (True, False):
        k = np.flatnonzero(at.z > 0.7 if front else at.z < -0.7)
        x, y = at.x[k].astype(np.float32), at.y[k].astype(np.float32)
        faces.append({"k": k, "x": x, "y": y, "lane": at.lane[k].astype(np.float32), "grain": at.grain[k]})
    k = np.flatnonzero((np.abs(at.z) < 0.7))  # the four rails that join front to back
    return {"hero": Hero("drums"), "score": Score(), "faces": faces, "joins": (k, at.x[k], at.y[k], at.z[k]),
            "tau": 9.0, "every": 2.0, "load": 0.0, "slap": 0.0, "step": 0, "act": 0, "acted": 0.0, "clock": 0.0,
            "fast": 0.0, "slow": 0.0, "most": 1e-3, "parted": 999.0, "gone": 0, "hits": 0}


def height(tau, every):
    """Where the loose line is: -1 slapped flat, 1 taut on the far side."""
    if tau < 0:
        return -1.0
    fall = every - 0.32
    if tau < fall or tau > every + 0.5:  # back up, or nothing came, so stay up
        return 1 - 2 * float(np.exp(-(tau / 0.33) ** 1.4))
    return max(-1.0, 1 - 2 * ((tau - fall) / 0.32) ** 2)


def whip(rgb, face, tau, every, flip, turn, tint, hot, bright):
    """The loose line, drawn from where it was a moment ago to where it is now."""
    a, b = (face["x"], face["y"]) if not turn else (face["y"], face["x"])
    now, was = height(tau, every), height(tau - 0.05, every)
    bend = 0.55 * np.exp(-tau / 0.55) * min(1.0, tau * 5) if tau < every else 0.0
    curve = bend * np.sin(4.4 * a - 7.0 * tau)
    b = b * flip - curve
    lo, hi = min(now, was) - 0.11, max(now, was) + 0.11
    body = np.clip((b - lo) * 25, 0, 1) * np.clip((hi - b) * 25, 0, 1)
    if now > 0.85:  # hanging taut, a thin line along the outside
        body = np.where(b > 0.93, 0.45, 0.0)
    on = np.flatnonzero(body > 0)
    k, body = face["k"][on], body[on, None]
    rgb[k] = rgb[k] * (1 - body) + (tint + (hot - tint) * float(np.exp(-tau / 0.5))) * (body * bright)


def slap(rgb, face, tau, flip, turn, hot, bright):
    """Flat on the deck, then splinters running out along it and up the sides."""
    a, b = (face["x"], face["y"]) if not turn else (face["y"], face["x"])
    a, b = np.abs(a), b * flip
    flat = (b < -0.72) * np.clip((a - 1.5 * (tau - 0.25)) * 12, 0, 1)
    reach = 2.4 * tau
    up = (b >= -0.72) * (np.abs(b + 0.8 - reach) < 0.16) * (face["lane"] > 0.35)
    body = flat * np.exp(-tau / 0.55) + up * np.exp(-tau / 0.4)
    on = np.flatnonzero(body > 0.02)
    k, body = face["k"][on], np.minimum(body[on, None], 1)
    rgb[k] = rgb[k] * (1 - body) + hot * (body * bright)


def render(f, rgb):
    st, c = f.state, f.colour
    s = st["score"].follow(f, st["hero"])
    ear, beats = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st.update(tau=9.0, parted=999.0, fast=0.0, slow=0.0, gone=0)
    st["clock"] += beats
    st["tau"] += beats
    st["acted"] += beats
    st["parted"] += beats
    st["load"] *= np.exp(-beats / 0.45)
    loud = float(np.sqrt(np.square(f.audio.wave).mean())) if f.audio.wave is not None and len(f.audio.wave) else f.energy * 0.3
    st["fast"] += (loud - st["fast"]) * (1 - np.exp(-beats / 1.5))
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-beats / 14))
    st["most"] = max(st["most"] * np.exp(-beats / 2000), st["fast"])
    calm = s.drive < 0.45

    # A line parts when the weight comes in, heard as a jump in loudness or as a drop
    bigger = st["fast"] > 1.3 * st["slow"] and st["fast"] > 0.75 * st["most"] and st["clock"] > 24
    if s.drop or bigger and ear.beat and st["acted"] > 16 and not calm:
        st["parted"], st["acted"], st["tau"] = 0.0, 0.0, 0.0
        st["act"] += 1
        st["gone"] = 0
    elif st["acted"] > 32 and ear.beat and not calm:
        st["acted"] = 0.0
        st["act"] += 1
        st["gone"] = 0
    # Mostly the deck, the sideways lash, the fan giving way and then two lines at once
    kind = st["act"] % 4
    side = -1 if st["act"] % 2 == 0 else 1

    if ear.kick:
        st["load"] = 1.0
        st["step"] += 1
    if ear.snap and st["tau"] > 0.85 and not calm:
        if st["tau"] < 4.5:
            st["every"] += (min(4.0, max(1.0, st["tau"])) - st["every"]) * 0.5
        st["tau"] = 0.0
        st["hits"] += 1
        st["gone"] = (st["gone"] + 1) % (STAYS + 1)
    load, tau, every = st["load"], st["tau"], st["every"]
    full = float(np.clip((s.drive - 0.3) / 0.4, 0, 1))
    built = min(1.0, 0.35 + s.opened / 48)
    # Quieter stretches of the beat stay small, so the loudest are the busiest
    power = 0.45 + 0.55 * float(np.clip((st["fast"] / st["most"] - 0.45) / 0.35, 0, 1))

    for n, face in enumerate(st["faces"]):
        k, x, y = face["k"], face["x"], face["y"]
        part = 1.0 if n == 0 else 0.45
        away = 1 - x * side  # distance from the tower
        # --- the tower, and the load of each kick running down it ---
        two = kind == 3 and full > 0.5
        mast = (away < 0.10) | (two & (away > 1.90))
        run = 1 - 2.2 * (1 - load)
        beam = 0.16 + 0.14 * load + 0.80 * (np.abs(y - run) < 0.26) * min(1.0, 2 * load)
        beam = beam * (y < -1 + 2.05 * max(built, 1 - full)) * (1.0 if not calm else 0.55)
        on = np.flatnonzero(mast)
        rgb[k[on]] += c["bone"] * (beam[on] * part * alive)[:, None]

        # --- the stays ---
        down = np.maximum(1 - y, 0)
        far = np.hypot(away, down)
        slot = np.arctan2(down, np.maximum(away, 1e-3)) / (np.pi / 2) * (STAYS + 1)
        hum = 0.10 * ear.rumble * np.sin(6.283 * 4 * st["clock"])
        near = np.rint(slot)
        width = (0.035 + 0.045 * ear.rumble * full + 0.03 * load * full) * (STAYS + 1) / (np.pi / 2)
        strung = (near >= 1) & (near <= max(2, round(STAYS * built)))
        if kind == 2 and full > 0.5:
            strung &= near > st["gone"]
        body = strung * (np.abs(slot - near + hum * (near % 2 * 2 - 1)) * far < width) * (away > 0.28) * (y < 0.72)
        bright = 0.20 + 0.40 * ear.rumble * power + 0.45 * load * ((near + st["step"]) % 2 < 1)
        if calm:
            bright = bright * 0.25
        on = np.flatnonzero(body)
        glow = (bright if np.ndim(bright) == 0 else bright[on]) * part * alive
        rgb[k[on]] += c["steel"] * (glow * np.ones(len(on), np.float32))[:, None]

        late = tau - 0.18 * n
        if full > 0.02:
            amount = full * part * alive * power
            turn = kind == 1
            flip = 1 if not turn else side  # sideways it goes from the tower to the far post
            whip(rgb, face, late, every, flip, turn, c["thread"], c["hot"], 0.85 * amount)
            if late >= 0 and late < 2.5:
                slap(rgb, face, late, flip, turn, c["hot"], 1.1 * amount)
            if two:
                whip(rgb, face, late, every, -flip, turn, c["steel"], c["hot"], 0.85 * amount)
                if late >= 0 and late < 2.5:
                    slap(rgb, face, late, -flip, turn, c["hot"], 0.8 * amount)
        if full < 0.98:
            # one line left along the roof, coming apart strand by strand
            fray = min(0.75, s.calm / 48) * (np.abs(x) < 0.95)
            line = (y > 0.8) & (face["grain"] > fray)
            tremble = 0.55 + 0.45 * np.sin(6.283 * (st["clock"] * 2 + 3 * x))
            on = np.flatnonzero(line)
            rgb[k[on]] += (c["hot"] + (c["thread"] - c["hot"]) * load) * (
                tremble[on] * (0.5 + 0.5 * ear.voice) * (1 - full) * part * alive)[:, None]

    # The slap goes through to the back along the deck
    if full > 0.02 and tau < 1.2:
        k, x, y, z = st["joins"]
        edge = 1 - 2.6 * tau
        body = (np.abs(z - edge) < 0.22) * (y < 0 if kind in (0, 2) else x * side < 0 if kind == 1 else 1.0)
        on = np.flatnonzero(body)
        rgb[k[on]] += c["hot"] * (0.8 * full * alive * np.exp(-tau / 0.6))

    # The moment it parts: everything goes dark but the lash
    if st["parted"] < 1.0:
        rgb *= 0.55 + 0.45 * st["parted"]
        for face in st["faces"][:1]:
            slap(rgb, face, st["parted"], 1, False, c["hot"], 0.7 * alive)
    rgb *= s.light
