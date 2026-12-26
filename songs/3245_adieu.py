"""The red lamp on the back of the last carriage. One long floor edge is a dull steel rail running away from you, and on
it a crimson lamp pulls out, a jolt for each chord, smaller every time. The rail it has left cools from rose to violet to
nothing. In the breakdown the train is gone: a pinprick at the far end, and one thin violet line of the way it went.
The drop is a tunnel. The lamp's glow comes roaring back along that one rail in warm gold, right up to your feet, and
then lit arches rush at you down the four long edges. After a second goodbye the lamp itself comes home: in every later
drop the crimson light rides the opposite rail, a jolt nearer with each chord, against the gold going by.
While the drums play the whole track moves. Before the drop it's all leaving: each kick sends a violet frame of light
from the front away down the cube, and sleepers run after it as far as the bass is loud. In the tunnel it all
turns round: gold frames rush up from the far end and break over the front, and snares throw signals up the front posts.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
CROWD_TURN = 1  # its best side faces the crowd
SONG = {"title": "Adieu", "artist": "Tchami", "bpm": 126.0, "seconds": 413}
SWATCHES = {"lamp": "#ff0a24", "rose": "#ff3a6e", "violet": "#5a14d8", "steel": "#5a6a80", "gold": "#ffae2e", "sodium": "#ff6a08"}


def turned(corner):
    """The same corner once CROWD_TURN has gone round: everything here is written as the crowd sees it."""
    return 4 * (corner & 1) + (corner & 2) + 1 - (corner >> 2)


def setup(cube):
    xyz = np.stack((-cube.xyz[:, 2], cube.xyz[:, 1], cube.xyz[:, 0]), 1)
    rails = []
    for near, far in ((5, 4), (1, 0), (7, 6), (3, 2)):  # the track you stand on, its twin, and the two above
        i, p = cube.route(turned(near), turned(far))
        rails.append((i, p.astype(np.float32)))
    i, p = rails[0]
    q = 1.35 - np.sort(np.abs(xyz[i]), axis=1)
    thin = np.hypot(q[:, 1], q[:, 2]) < 0.12  # the outermost strip: the rail's own shine
    z = xyz[:, 2]
    # How far along the tunnel each light is, in metres: the far mouth, the four long edges, then the front from its corners in
    at = Place(cube)
    deep = z + 1.3
    long_ = np.minimum(np.abs(xyz[:, 0]), np.abs(xyz[:, 1])) > 0.95
    way = np.where(long_, deep, np.where(z > 0, 2.6 + 1.0 * at.arm, -0.7 * at.arm)).astype(np.float32)
    ties = np.flatnonzero(long_)
    signal = np.flatnonzero((np.abs(xyz[:, 0]) > 0.95) & (z > 0.95))
    x, y = xyz[:, 0], xyz[:, 1]
    front = np.flatnonzero(z > 0.92)
    gap = np.hypot(x[front] - 1.3, y[front] + 1.3) / 2.6  # from where the rail meets your feet
    return {
        "hero": Hero("stab"), "score": Score(), "rails": rails, "thin": thin, "sleeper": (p * 16 % 1 < 0.5), "low": np.hypot(q[:, 1], q[:, 2]) < 0.36,
        "heat": np.zeros(len(i), np.float32), "at": 0.06, "shown": 0.06, "jolt": 0.0, "front": front, "gap": gap.astype(np.float32),
        "mouth": front[np.sort(np.abs(xyz[front]), axis=1)[:, 1] > 1.2],
        "roar": 9.0, "arches": [], "way": way, "ties": ties, "tie_z": deep[ties].astype(np.float32), "signal": signal, "signal_y": xyz[signal, 1].astype(np.float32),
        "signal_lane": at.lane[signal], "frames": [], "flags": [], "bass": 0.0, "run": 0.0, "home": 1.0, "home_at": 1.0, "steps": 0, "arrive": 0.0, "gone": 0.0, "last": 0,
    }


def lamp_on(rgb, index, p, at, size, tint, power):
    """A hard round lamp on a rail with a short halo."""
    d = np.abs(p - at)
    light = np.where(d < size, 1.0, 0.28 * np.clip(1 - (d - size) / (1.6 * size + 0.01), 0, 1)) * power
    on = light > 0
    rgb[index[on]] = np.maximum(rgb[index[on]], light[on][:, None] * tint)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    beats = dt / s.span
    awake = min(1.0, 4 * f.energy)
    if f.discontinuity:
        st["arches"].clear(), st["frames"].clear(), st["flags"].clear()
        st["heat"][:] = 0
        st.update(at=0.06, shown=0.06, roar=9.0, home=1.0, home_at=1.0, gone=0.0)
    rail, p = st["rails"][0]
    storming = s.storm > 0.5 and s.drops > 0
    calm = s.calm > 4 and s.since > 8

    if s.drop:
        st["arches"].clear()
        st["frames"][:] = [[1.15, 1, 2.2], [0.75, 1, 1.2]]  # the biggest frame of all is already at the front, another right behind it
        st["heat"][:] = 0
        st.update(roar=0.0, home=1.0, home_at=1.0, at=0.06, shown=0.06, last=0)
    st["roar"] = min(99.0, st["roar"] + beats)
    st["gone"] += (float(calm) - st["gone"]) * (1 - np.exp(-beats / (6 if calm else 1)))
    st["jolt"] *= np.exp(-beats / 0.35)
    st["arrive"] *= np.exp(-beats / 0.7)
    if h.note:
        st["jolt"] = 1.0
        if storming:
            st["home"] = max(0.0, st["home"] - 0.022 * (0.4 + st["home"]))
        else:  # always a share of what's left, so it never quite arrives
            st["at"] += (0.97 - st["at"]) * 0.028
    st["at"] += (0.97 - st["at"]) * (1 - np.exp(-beats / 18)) * st["gone"]
    quick = 1 - np.exp(-beats / 0.12)
    st["shown"] += (st["at"] - st["shown"]) * quick
    st["home_at"] += (st["home"] - st["home_at"]) * quick

    # --- the goodbye: the rail, the warmth left in it, the lamp ---
    away = 1.0 - min(1.0, s.storm * 1.6) * (s.drops > 0)
    if away > 0.02:
        steel = st["thin"] * st["sleeper"] * (0.30 + 0.14 * s.ear.thump) * (1 - 0.8 * st["gone"]) * (p > st["shown"])
        rgb[rail] += (steel * away * awake)[:, None] * c["steel"]
        heat = st["heat"]
        heat *= np.exp(-beats / 11)
        heat[np.abs(p - st["shown"]) < 0.05 + 0.03 * st["jolt"]] = 1.0
        warm = np.clip((heat - 0.35) / 0.5, 0, 1)[:, None]
        fading = np.clip(heat * 1.5 - 0.05, 0, 1) * (p < st["shown"]) * st["low"] * (0.30 + 0.15 * st["jolt"])
        rgb[rail] += (fading * away * awake)[:, None] * (c["violet"] + (c["rose"] - c["violet"]) * warm)
        rgb[rail] += (st["thin"] * (p < st["shown"]) * 0.45 * st["gone"] * away * awake)[:, None] * c["violet"]

    # --- the tunnel ---
    roar = st["roar"]
    if roar < 4:  # the glow comes back along the one rail, right up to your feet
        edge = 0.6 * (1 - min(1.0, roar / 0.9) ** 1.4)
        body = (p > edge) * np.clip(1 - (p - edge) * 0.55, 0, 1) * np.clip((4 - roar) / 1.5, 0, 1)
        rgb[rail] += body[:, None] * (c["gold"] + (c["sodium"] - c["gold"]) * np.clip((p - edge) * 1.4, 0, 1)[:, None])
        if roar >= 0.9 and st["last"] == 0:
            st["arrive"], st["last"] = 1.0, 1
    if storming:
        rgb[rail] += (st["thin"] * (0.35 + 0.35 * s.ear.thump) * s.storm)[:, None] * c["sodium"]
        if s.ear.beat and roar > 0.9:
            pair = int(s.scene) % 4
            who = ((0, 1, 2, 3), (0, 1), (2, 3), (0, 1, 2, 3))[pair]
            if pair == 3:  # one lamp at a time, round the tunnel's mouth
                who = ((0, 1, 3, 2)[st["steps"] % 4],)
            st["steps"] += 1
            st["arches"].append([1.15, who])
        for arch in st["arches"]:
            arch[0] -= beats * (0.16 + 0.55 * (1.15 - arch[0]))  # faster the nearer it gets
            # a lit arch is one hard dash on each edge, longer the nearer it is
            size = 0.03 + 0.19 * (1.0 - min(1.0, max(0.0, arch[0])))
            for k in arch[1]:
                if k == 1 and s.drops > 1:
                    continue  # that rail is the lamp's
                index, q = st["rails"][k]
                on = np.abs(q - arch[0]) < size
                rgb[index[on]] = np.maximum(rgb[index[on]], c["gold"] * (0.55 + 0.45 * s.ear.thump) * s.storm)
            if arch[0] < 0 and arch[0] > -0.5:
                st["arrive"] = max(st["arrive"], 0.55)
                arch[0] = -1.0
        st["arches"] = [a for a in st["arches"] if a[0] > -0.5]
    if st["arrive"] > 0.03:  # it breaks over the mouth of the tunnel from where you stand
        reach = (1 - st["arrive"]) * 1.5
        near = np.abs(st["gap"] - reach) < 0.2
        rgb[st["front"][near]] += st["arrive"] * 0.9 * c["sodium"]
    # --- the track, as hard as the drums ---
    # Before a drop the kick can be gone while the song climbs. Then the beat and the climb carry it
    ear, climb = s.ear, 0.0 if storming else 0.8 * s.ear.lift
    go = max(s.drive, climb) * awake * (1.0 if storming else 0.75)
    st["bass"] += (ear.rumble - st["bass"]) * (1 - np.exp(-beats / (0.06 if ear.rumble > st["bass"] else 0.25)))
    if go > 0.1:
        toward = 1 if storming else -1
        st["run"] += beats * toward * (0.75 if storming else 0.45)
        tie = (st["tie_z"] - st["run"]) % 0.52 < 0.09 + 0.15 * st["bass"]
        near = st["tie_z"] if storming else 2.6 - st["tie_z"]
        far = near < 0.5 + 2.4 * st["bass"]  # the bass lights it from where it all starts
        rgb[st["ties"]] += (tie * far * (0.25 + 0.55 * st["bass"]) * go)[:, None] * (c["sodium"] if storming else c["violet"] * 0.7 + c["steel"] * 0.5)
        if ear.kick or climb > s.drive and ear.beat:
            st["frames"].append([0.0, toward, 0.62 if storming else 0.45])
            del st["frames"][:-3]
        if ear.snap:
            st["flags"] = st["flags"][-1:] + [0.0]
        # The mouth of the tunnel is always there, a thin frame at the front that swells with the bass
        glow = (0.20 + 0.55 * st["bass"] + 0.20 * ear.thump) * go
        rgb[st["mouth"]] += glow * (c["sodium"] if storming else 0.75 * c["violet"] + 0.2 * c["rose"])
        for one in st["frames"]:
            a = one[0]
            if one[1] > 0:  # coming
                behind = -0.7 + 1.1 * a + 1.7 * a * a - st["way"]
                tint = c["gold"]
            else:  # going
                behind = st["way"] - (3.6 - 2.3 * a)
                tint = c["violet"] * 0.8 + c["rose"] * 0.45
            shell = np.clip(behind * 14, 0, 1) * np.clip(2.2 * (1 - behind / one[2]), 0, 1)
            on = np.flatnonzero(shell)
            rgb[on] += (shell[on] * go * min(1.0, (2.0 - a) * 3))[:, None] * tint
        for a in st["flags"]:
            behind = -1.1 + 2.9 * a + 0.4 * st["signal_lane"] - st["signal_y"]
            lit = np.clip(behind * 14, 0, 1) * np.clip(2 * (1 - behind / 0.5), 0, 1) * np.clip(1.4 - a, 0, 1)
            rgb[st["signal"]] += (lit * go)[:, None] * c["rose"]
    for one in st["frames"]:
        one[0] += beats
    st["frames"] = [one for one in st["frames"] if one[0] < 2.0]
    st["flags"] = [a + beats for a in st["flags"] if a < 1.4]
    rgb *= s.light

    # --- the lamp, last ---
    glow = s.hero_light * awake
    if away > 0.02:
        size = 0.15 * (1 - st["shown"]) ** 0.8 + 0.012
        lamp_on(rgb, rail, p, st["shown"], size * (1 + 0.35 * st["jolt"]), c["lamp"], glow * away * (0.72 + 0.28 * st["jolt"]))
    if storming and s.drops > 1:
        index, q = st["rails"][1]
        size = 0.03 + 0.15 * (1 - st["home_at"])
        lamp_on(rgb, index, q, st["home_at"], size * (1 + 0.3 * st["jolt"]), c["lamp"], glow * (0.75 + 0.25 * st["jolt"]))
