"""Evocation calls a Morning Glory cloud out of a mauve dawn. A pearl cylinder
rolls backwards across the roof, rising on the crowd side and falling at the rear.
Notes prise open apricot seams in the bank. The first squall sends three curls
over the truss, the second bends their axis into a V and shears the tips apart."""
import numpy as np
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Evocation", "artist": "KOAN Sound", "bpm": 179.82, "seconds": 174}
SWATCHES = {"dawn": "#a339a1", "rain": "#5847b3", "pearl": "#c5c9e7",
            "sun": "#ff8830", "silver": "#fff1cb"}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Unwrap the cylindrical surface onto the end trusses. Zero is the foot
    # of the front post. Lateral shear makes the front rail catch a moving arc.
    turn = np.arctan2(y, z) / (2*np.pi) + .125
    face = z > .70
    rim = np.flatnonzero(face & (~cube.posts | (np.abs(y) > .5)))
    floor = np.flatnonzero((y < -.74) & ~cube.posts & (z > -.72))
    return dict(score=Score(), call=Hero("lead", 330, 780), turn=turn, x=x, y=y, z=z,
                fog=(.29 + .71*np.clip(.5+z*.7, 0, 1)), rim=rim, floor=floor,
                horizon=np.sign(x[rim]) * (np.minimum(.92, np.abs(x[rim])) + np.maximum(0, .85-np.abs(y[rim]))), high=y[rim] > 0, shore=x[floor] + .48*z[floor],
                roll=.38, time=0., kick=10., clap=10., notes=[], wind=0., side=1)


def paint(rgb, tone, val, region=None):
    j = np.flatnonzero(val > .014)
    k = j if region is None else region[j]
    power = val[j].astype(np.float32)
    for i in range(3):
        rgb[k, i] += tone[i] * power


def render(f, rgb):
    d, c = f.state, f.colour
    h = d["call"]
    s = d["score"].follow(f, h)
    db, e = f.dt / s.span, s.ear
    if f.discontinuity:
        d.update(roll=.38, time=0., kick=10., clap=10., notes=[], wind=0., side=1)
    if s.drop:
        d.update(roll=.07, time=0., notes=[])
    d["time"] += db
    t = d["time"]
    d["kick"] = 0. if e.kick else d["kick"] + db
    d["clap"] = 0. if e.snap else d["clap"] + db
    if h.note:
        d["side"] *= -1
        d["notes"] = [[0., (h.pitch-.5)*1.35, d["side"]]] + d["notes"][:2]
    for note in d["notes"]:
        note[0] += db
    d["notes"] = [n for n in d["notes"] if n[0] < 3]
    swell = min(1., e.rumble*1.15)
    gust = min(1., max(0., (11-s.since)/3))
    drive = max(gust, s.drive)
    d["wind"] += (swell - d["wind"]) * (1 - np.exp(-db/.38))
    weight = d["wind"]
    alive = min(1., f.energy*3.7)
    light = alive * (.19 + .81*min(1., max(0., s.togo/10)))
    second = s.drops >= 2
    sign = 1 if int(t//16) % 2 else -1
    x, y, z = d["x"], d["y"], d["z"]
    # The rolling edge runs up the front and over. A bass surge fattens
    # the leading bank, a kick makes it slip a little further over the roof.
    d["roll"] += db*(.014 + drive*(.018+.035*weight) + .065*e.thump*drive + .055*gust)
    lean = .083*np.sin(t*np.pi/16) + .05*sign
    bow = .165*np.abs(x) if second else .064*x*x
    skew = lean*x + bow + .016*np.sin(6*x + t*.48)
    phi = d["turn"] - d["roll"] + skew
    width = .036 + .017*drive + .015*weight
    # Pearl lip, violet underside, then a real dark interior.
    r = phi - np.rint(phi)
    soft = np.clip(1 - np.abs(r+.014)/width, 0, 1)
    lip = np.clip(1.2 - np.abs(r-.012)/(.017+.01*drive), 0, 1)
    bank = (.32 + .34*drive + .27*weight) * d["fog"]
    paint(rgb, c["rain"], soft * bank)
    paint(rgb, c["pearl"], lip * bank)
    if drive > .3 or s.storm > .45:
        # Two more rollers behind the first on impact. On later bars the
        # second one peels off alternately towards each side.
        gap = .245 + .057*np.sin(t*np.pi/8)
        q = r + gap + (.06*sign*x if s.scene%2 else 0.)
        tail = np.abs(q - np.rint(q))
        paint(rgb, c["pearl"], np.clip(1-tail/.033, 0, 1)*bank*(.58+.42*gust))
        if gust > .01 or (s.storm > .65 and int(t//8)%2):
            q = r + 2*gap - .05*x*sign
            edge = np.abs(q - np.rint(q))
            paint(rgb, c["sun"], np.clip(1-edge/.026, 0, 1)*bank)
    # The warm floor is torn into two ripples by a kick.
    shore = d["shore"]
    low = np.abs(shore - .34 - .17*np.sin(t*.32))
    pool = np.clip((.51 + .23*weight - low)*5, 0, 1)
    wake = np.clip(1 - np.abs(low - 1.35*d["kick"])/.28, 0, 1)
    paint(rgb, c["dawn"], pool*(.31 + .37*weight) + wake*drive, d["floor"])
    # A snare tears a sloping strip out of the front of the cloud.
    lift = 1.18 - 1.65*d["clap"] - .56*sign*x + .36*(z-1)
    tear = np.clip(1 - np.abs(y-lift)/.26, 0, 1)
    paint(rgb, c["pearl"], tear*drive*d["fog"]*np.exp(-.94*d["clap"]))
    # Bass pressure curls up from the horizon on both posts.
    curl = np.abs(y + .78 - weight*(.73 + .45*np.sin(t*.63+x)))
    paint(rgb, c["dawn"], np.clip(1-curl/.24, 0, 1)*(z > .73)*drive*(.41+.57*swell))
    rgb *= light*s.light*(1.14+.26*gust-.22*h.level)

    # Each call opens at a pitch-dependent longitude. The two bright edges
    # fly apart, leaving a narrow band of peach with a dark centre.
    a, top = d["horizon"], d["high"]
    sun = np.zeros_like(a)
    for age, pos, hand in d["notes"]:
        offset = np.abs(a-pos*hand) - (.09 + .69*age)
        seam = np.clip(1 - np.abs(offset)/.185, 0, 1) * np.exp(-age/1.14)
        np.maximum(sun, seam * np.where(top, 1., .13+.34*drive), out=sun)
    line = np.clip(1 - np.abs(a-.72*np.sin(.28*t))/.36, 0, 1)
    paint(rgb, c["sun"], (1.52*sun + line*top*(.24+.58*h.level)) * alive*s.hero_light, d["rim"])
    paint(rgb, c["silver"], np.maximum(0., sun-.48)*1.47*alive*s.hero_light, d["rim"])
