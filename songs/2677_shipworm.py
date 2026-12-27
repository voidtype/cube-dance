"""The Hole Pt. 1 cuts away a ship's timbers from within. A rasp bores a chalk-lipped
hole in the front post, then several in sympathy, the pitch bending each across the grain.
At the drop the sea punches through the holes. Kicks force green water down the bores,
snares split the joints and strip off long flakes. The wreck drains back to bare oak."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Hole Pt. 1", "artist": "Noisia", "bpm": 172, "seconds": 228}
SWATCHES = {"oak": "#e57513", "chalk": "#ffedb6", "sea": "#00b86b",
            "spume": "#47ffd1", "rot": "#aa3606"}


def setup(cube):
    at = Place(cube)
    # Each beam has its own growth rings. Adjacent strips meet the cutting
    # edge at different depths, like slices of the same curved tunnel.
    edges = np.concatenate(cube.paths)
    beam = np.concatenate([np.full(len(row), k) for k, row in enumerate(cube.paths)])
    u = cube.xyz[edges, beam // 4].astype(np.float32)
    grain = at.lane[edges].astype(np.float32)
    curl = 0.17 * (grain - .5) + .042 * np.sin(10 * u + 6 * grain)
    joints = np.flatnonzero(at.corner)
    return dict(hero=Hero("bass", 68, 265), score=Score(), edges=edges, b=beam,
                u=u, curl=curl, grain=grain, fleck=at.grain[edges],
                rings=(.45 + .52 * grain + .1 * np.sin(22*u + 8*grain)),
                joints=joints, joint=at.near[joints], cross=cube.diagonals[joints],
                starts=np.array([.2,0,.7,.4,.55,.05,.35,.55,0,.38,.73,.9], np.float32),
                kick=5., split=5., bite=0, side=0, motion=0., bend=.4, rasp=0.,
                wake=np.zeros((cube.n, 3), np.float32))


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, db = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(kick=5., split=5., bite=0, side=0, motion=0., bend=.4, rasp=0.)
        st["wake"].fill(0)
    if e.kick or s.drop:
        st["kick"] = 0.
    else:
        st["kick"] += db
    if e.snap:
        st["side"] ^= 1
        st["split"] = 0.
    else:
        st["split"] += db
    if h.note:
        st["bite"] += 1
    st["rasp"] = max(h.level, st["rasp"] * np.exp(-db * 4))
    st["bend"] += (h.pitch - st["bend"]) * (1 - np.exp(-db * 6))
    st["motion"] += db * (.048 + .23 * h.level + .08 * s.drive)
    act = (s.scene + 2 * (s.drops > 1)) % 4
    answer, turn = e.beats // 8 % 2, e.beats // 16 % 2
    flood = min(1., max(0., (11. - s.since) / 3.))
    drive = max(s.drive, flood)
    wet = max(flood, drive * (.88 if s.drops else .15))
    alive = .23 + .77 * min(1., f.energy * 3)
    build = .35 + .65 * min(1., max(0., s.togo / 8))
    b, u, g, grain = st["b"], st["u"], st["curl"], st["grain"]
    front = (b < 8) & (b % 2 == 1)
    # Different cross sections of the tunnels. The bass opens the mouth
    # while its overtones shift the cutting head along the timber.
    phase = st["starts"] * (2*np.pi) + st["motion"]
    centre = (.26 + .18 * drive) * np.sin(phase) + .31 * (st["bend"] - .35)
    if act == 1:
        centre = .47 * np.sign(np.cos(phase)) * np.abs(np.cos(phase)) ** .5
    if turn:
        centre *= -1
    d = np.abs(u + g - centre[b])
    if act == 2 or s.drops >= 2 and flood:
        d = np.abs(np.abs(u + g - .4 * centre[b]) - .46) * 1.8
    if act == 3:
        d = np.abs(u + g + .55 * np.sin(phase[b] + grain * 2.3))
    order = ((b * 5 + st["bite"] // 2 + 2 * answer) % 6)
    active = front | ((order < (1 + 2 * flood)) & (drive > .35))
    # As the hold floods, one plank at a time breaks free of the hull.
    loose = front & (b == (5, 3, 7, 1)[(e.beats // 4 + answer) % 4])
    cutting = (b == 5) | (st["bite"] > 3) | (s.opened > 6) | (s.drops > 0)
    radius = (.115 + .31 * st["rasp"] + .14 * e.rumble + .065 * (order < 3)) * cutting
    gap = d - radius
    oak = (gap > .07) & (gap < .31 + .16 * (1 - drive) + .1 * flood) & ~loose
    intact = (b == 5) | (b == 3) | (b == 7) | (s.opened > 5) | (s.drops > 0)
    oak &= active & intact & ((grain < .8 - .32 * wet) | (st["fleck"] > .89))
    wood = st["rings"] * oak * (.63 - .27 * wet)
    # Sea green cores leave a ring of true black between jet and chalk.
    nose = 1.52 * st["kick"] + .15
    jet = np.clip((.59 * radius - d) * 30, 0, 1) * active * (~loose | (wet > .9))
    surge = np.clip((.27 - np.abs(d - nose)) * 9, 0, 1)
    surge *= front | (order == 0)
    sea = wet * jet * (.54 + .44 * e.rumble + .34 * flood)
    foam = drive * surge * (.36 + .38 * wet)
    # Snare tears a diagonal pair of joints apart, travelling inwards along the grain.
    split = st["split"]
    tear = np.clip((.32 - np.abs(1 - np.abs(u) - split * 1.41 - g))*11, 0, 1)
    torn = tear * (grain > .4) * front * drive
    j = st["joint"]
    diag = ((j // 4) ^ (j // 2 % 2)) == st["side"]
    joint = (j % 2 == 1) | (flood > .5)
    crack = joint * diag * np.exp(-split * 2.3) * (.28 + .44 * drive)
    seams = st["cross"] * joint * (.15 + .34 * e.air) * (1 - wet)
    rgb[st["joints"]] += (c["oak"] * seams[:, None] + c["chalk"] * crack[:, None])
    ix = st["edges"]
    scale = s.light * alive * build
    rgb *= scale
    rim = np.clip((.067 + .035 * h.level - np.abs(gap)) * 32, 0, 1)
    rim *= active & cutting
    edge = rim * (.32 + .92 * h.level + .32 * flood) * s.hero_light * alive
    spray = c["spume"] if s.drops else c["rot"]
    wood += torn
    for k in range(3):
        rgb[ix, k] += scale * (wood * c["oak"][k] + sea * c["sea"][k] + foam * spray[k]) + edge * c["chalk"][k]
    # Brief wake behind the water. Keep the first impact sharp.
    wake = st["wake"]
    wake += (rgb - wake) * (1. if s.drop else 1 - np.exp(-db / .19))
    rgb *= .25
    rgb += .75 * wake
