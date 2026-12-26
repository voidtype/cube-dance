"""Someone goes round a seized old frame with an oil can.

The joints are rusted: each corner shivers dark red and jams on the snare. A honey bead creeps along one edge
at a time, glowing with the voice, and soaks into each sore corner in turn. An oiled corner goes butter gold and
starts to swing, its light leaning from one arm to the next. The drop is the first full turn without a squeak:
a gate of light goes once right round the cube, and behind it whole edges start to glide past each other.
Later the gate keeps turning alone, or every corner swings while beads run off down the edges. The second drop
hangs two gates that turn against each other, polished to cool steel along their leading sides.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Care For Me", "artist": "Joe Ford & Document One", "bpm": 175, "seconds": 294}
SWATCHES = {"rust": "#d0260a", "grey": "#59606a", "honey": "#ff9a0c", "butter": "#ffcf55", "steel": "#c4e4ff"}
KNOBS = {"glide": Knob(1.0, 0.2, 2.0), "rust": Knob(1.0, 0, 1.3)}
PADS = {"oil": Pad("fire", "honey"), "seize": Pad("hold", "rust")}
ROUND = (1, 5, 7, 3, 2, 6, 4, 0)  # the way round with the can: each corner is next to the last


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    axis = np.abs(p).argmin(1)
    sign = np.where(p >= 0, 1, -1)
    other = sign.copy()
    other[np.arange(cube.n), axis] = 1
    along = p[np.arange(cube.n), axis]
    corners = []
    for k, c in enumerate(np.sign(cube.corner_xyz)):
        gap = np.abs(p - c)                       # how far along each arm from this corner
        idx = np.flatnonzero(gap.max(1) < 0.98)
        g = gap[idx]
        arm = g.argmax(1)
        corners.append((idx, arm, g.max(1), np.flatnonzero(cube.corners[idx]), k))
    edges = [np.flatnonzero(axis == a) for a in range(3)]
    return {"hero": Hero("voice", 300, 1100), "score": Score(), "corners": corners, "axis": axis,
            "edges": [(i, along[i], other[i].prod(1).astype(np.float32)) for i in edges],
            "around": at.around.astype(np.float32), "grain": at.grain, "lane": at.lane, "along": along,
            "free": np.zeros(8), "leg": 0, "gone": 0.0, "swing": 0.0, "slide": 0.0, "gate": 0.0, "beads": [],
            "jam": 0.0, "sent": 0, "calmed": False}


def _hinge(around, where, wide):
    """A gate leaf hung on the middle of the cube, seen where it cuts the frame. Also how far behind its front."""
    behind = (where - around) % 1.0
    return np.clip(behind * 60, 0, 1) * np.clip((wide - behind) * 40, 0, 1), behind


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, beats, alive = s.ear, f.dt / s.span, min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["beads"].clear()
        st["free"][:] = 0
        st.update(leg=0, gone=0.0, calmed=False)
    way = 0 if f.freeze else -1 if f.reverse else 1
    storm, raging, second = s.storm, s.storm > 0.5, s.drops > 0 and s.drops % 2 == 0
    scene = s.scene % 4 if raging else -1
    free = st["free"]
    if s.drop:
        free[:] = 1
        st["gate"], st["calmed"] = 0.0, False
    elif s.calm > 6 and not st["calmed"] and s.drops:  # left alone, it all rusts up again
        free[:] = 0
        st["calmed"] = True
    seized = f.pad["seize"].held
    loose = free * (1 - seized)

    # --- the frame: a few cold strips that stick and give a little on each kick
    st["jam"] = 1.0 if ear.snap else st["jam"] * np.exp(-beats / 0.45)
    stiff = (1 - storm) * alive
    if stiff > 0.02:
        nudge = 0.05 * np.round(3 * ear.thump) / 3
        stuck = (st["lane"] < 0.17) * (np.abs(st["along"] + 0.25 - 3 * st["lane"] + nudge) < 0.42)
        rgb += c["grey"] * (stuck * stiff * 0.75)[:, None]

    # --- the corners: rusted ones shiver, oiled ones swing
    st["swing"] += way * beats / 8 * f.knob["glide"]
    swinging = 1.0 if scene in (-1, 2) else 0.0
    for idx, arm, far, core, k in st["corners"]:
        rust = 1 - loose[k]
        if rust > 0.02 and (stiff > 0.02 or seized):
            here = idx[core]
            shake = (st["grain"][here] + 0.13 * int(f.t * 9 + k)) % 1.0 < 0.40 + 0.35 * st["jam"]
            rgb[here] += c["rust"] * (shake * rust * max(stiff, seized) * f.knob["rust"] * (0.62 + 0.45 * st["jam"]))[:, None]
        if loose[k] > 0.02 and swinging:
            a = st["swing"] * TAU + k * 2.4
            lean = 0.36 + 0.34 * np.cos(a + arm * TAU / 3) * loose[k]
            bright = np.clip((lean - far) * 16, 0, 1)
            power = loose[k] * alive * (0.85 if raging else 0.62) * (0.8 + 0.2 * ear.thump)
            rgb[idx] += c["butter"] * (bright * power)[:, None]

    # --- the drop: a full turn of the gate, and what it sets free behind it
    st["slide"] += way * beats / 16 * f.knob["glide"] * (1.5 if second else 1.0)
    first = s.since < 6 and s.drops > 0
    turn = s.since / 6 if first else 1.0
    if storm > 0.02:
        q = st["slide"] * TAU
        if scene in (0, 3) or first:
            pair = (1, 0) if not second else (1, 2)
            if scene == 3:
                pair = (1, 2) if not second else (0, 2)
            for a in pair:
                idx, along, sgn = st["edges"][a]
                bar = np.clip((0.40 - np.abs(along - 0.60 * sgn * np.sin(q * 2 + a * 0.9))) * 14, 0, 1)
                if first:
                    bar = bar * (st["around"][idx] < turn)
                tone = c["butter"] if a == 1 else c["honey"]
                rgb[idx] += tone * (bar * storm * (0.72 + 0.22 * ear.thump))[:, None]
        if first or scene in (1, 3):
            st["gate"] += 0 if first else way * beats / 16 * f.knob["glide"]
            where = turn if first else st["gate"]
            wide = 0.24 if first else 0.15 + 0.04 * ear.rumble
            leaves = [where] if not second else [where, 0.5 + where]
            if scene == 1 and not second:
                leaves.append(where + 0.5)
            for n, at in enumerate(leaves):
                back = second and n
                leaf, behind = _hinge(1 - st["around"] if back else st["around"], at, wide)
                rgb *= (1 - 0.8 * leaf * storm)[:, None]
                rgb += c["butter"] * (leaf * storm * (1.0 - 0.5 * behind / wide * (behind < wide)))[:, None]
                lip = np.clip((0.022 - behind) * 90, 0, 1)
                rgb += c["steel"] * (lip * storm * (0.8 if second else 0.35))[:, None]
    if s.drops and s.since < 5:  # every joint comes loose at once
        loosed = np.exp(-s.since / 1.4) * storm
        for idx, arm, far, core, k in st["corners"]:
            rgb[idx] += c["honey"] * (np.clip((0.30 + 0.35 * min(1.0, s.since / 1.5) - far) * 14, 0, 1) * loosed)[:, None]
    rgb *= s.light

    # --- the bead, and the oil soaking in
    glow = alive * s.hero_light
    if storm < 0.3:
        st["gone"] = max(0.0, st["gone"] + way * beats / (6 if s.drive > 0.5 else 8))
        if f.pad["oil"].pressed or st["gone"] >= 1:
            free[ROUND[(st["leg"] + 1) % 8]] = 1
            st["leg"], st["gone"] = (st["leg"] + 1) % 8, 0.0
            if st["leg"] == 7 and free.all():  # all done: the first ones have dried out again
                free[:4] = 0.0
        a, b = ROUND[st["leg"]], ROUND[(st["leg"] + 1) % 8]
        idx, along = f.cube.route(a, b)
        u = max(0.0, st["gone"])
        head = u + 0.03 * np.sin(u * TAU * 3)  # it creeps, and waits, and creeps
        size = 0.055 + 0.06 * h.level
        dot = np.clip((size - np.abs(along - head)) * 40, 0, 1)
        film = np.clip((head - along) * 40, 0, 1) * np.exp(-np.maximum(head - along, 0) / 0.30)
        power = glow * (1 - storm / 0.3)
        rgb[idx] = np.maximum(rgb[idx], c["honey"] * (np.maximum(dot, 0.50 * film) * power * (0.8 + 0.2 * h.level))[:, None])
        rgb[idx] += c["butter"] * (dot * power * 0.6 * h.level)[:, None]
    elif h.note and raging:  # running free: each sung note lets one go
        st["sent"] += 1
        a = ROUND[(st["sent"] * 3) % 8]
        st["beads"] = st["beads"][-3:] + [[0.0, a, a ^ (4, 2, 1)[st["sent"] % 3]]]
    for bead in st["beads"]:
        bead[0] += beats / 1.5
        idx, along = f.cube.route(bead[1], bead[2])
        behind = bead[0] * 1.15 - along
        dot = np.clip(behind * 25, 0, 1) * np.clip((0.34 - behind) * 12, 0, 1) * glow
        rgb[idx] *= (1 - 0.8 * dot)[:, None]
        rgb[idx] += (c["honey"] * 0.3 + c["steel"] * 0.85) * dot[:, None]
    st["beads"] = [b for b in st["beads"] if b[0] < 1.3]
    np.clip(rgb, 0, 1, out=rgb)
