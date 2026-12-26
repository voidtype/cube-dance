"""Autumn in Amsterdam. Rose step gables and their turquoise doubles, a bicycle
lamp picking out a different house on each piano note. The backbeat shakes copper
leaves down the quays. In the break only the lamp and a few houses remain.
A boat tears the lower street apart at the drop, then two boats cross at the next."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Topic - Autumn in Amsterdam", "artist": "Jazzwaves", "bpm": 118.0, "seconds": 166}
SWATCHES = {"brick": "#fc4264", "water": "#00889d", "leaf": "#ff5806",
            "foam": "#55ffdf", "lamp": "#fff2ac", "pane": "#ffa344"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    # Three streets. On the side canals distance runs away from the audience.
    side = np.isin(g.edge, [3, 7, 9, 11]) & ~g.corner
    road = np.where(side, z, x)
    post = g.post
    roof = 1 - np.abs(y)
    front = (z > .72) & ~side
    keep = np.flatnonzero(front | (side & (np.abs(x)>.95) & (z>-.4)) |
                          (~side & (z<-.95) & (np.abs(x)<.95) & ~g.corner))
    return dict(hero=Hero("lead", 287, 840), score=Score(), x=x[keep], y=y[keep], z=z[keep],
                road=road[keep], post=post[keep], side=side[keep], front=front[keep],
                keep=keep, roof=roof[keep], upper=y[keep]>0, facade=(~post & ~g.corner)[keep],
                grain=g.grain[keep],
                time=0., lamp=0., goal=0., light=9., kick=9., leaves=[], count=0, origin=0)


def add(rgb, colour, mask):
    for j in range(3):
        rgb[:, j] += colour[j] * mask


def render(f, rgb):
    st, c = f.state, f.colour
    output, rgb = rgb, rgb[st['keep']]
    if f.discontinuity:
        st.update(time=0., lamp=0., goal=0., light=9., kick=9., leaves=[], count=0, origin=0)
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if s.drop:
        st["origin"] = e.beats
    beat = e.beats - st["origin"]
    answer, turn, scene = beat//8 % 2, beat//16 % 2, s.scene % 3
    st["time"] += dt
    t = st["time"]
    alive = min(1., f.energy * 3)
    launch = min(1., max(0.,(10 - s.since)/2))
    drive = max(s.drive, launch)
    busy = drive * min(1., .42 + s.opened/28 + launch)
    x, y, z, u = st["x"], st["y"], st["z"], st["road"]
    post, up, front = st["post"], st["upper"], st["front"]
    st["kick"] = 0. if e.kick else st["kick"] + dt
    st["light"] += dt
    if h.note:
        st["count"] += 1
        st["light"] = 0.
        # Low notes pedal left, high notes right. Repeat notes move to the next window.
        slot = int(np.clip(h.pitch * 6, 0, 4)) - 2
        if abs(st["goal"] - .33*slot) < .08:
            slot += -1 if slot > 0 else 1
        st["goal"] = .33 * slot
    st["lamp"] += (st["goal"] - st["lamp"]) * (1 - np.exp(-dt*13))
    lamp = st["lamp"] + .07*np.sin(t*1.57)
    if e.snap:
        st["leaves"] = st["leaves"][-1:] + [[0., 1 if (e.beats+answer)%2 else -1]]

    # The lower street fractures into strips that go out of register as the boat passes.
    second = s.drops >= 2
    crossing = 1 - np.abs(x) * 2 if second else x
    bow = -1.15 + .35*s.since
    wake = (bow - crossing - .35*(1-z)).astype(np.float32)
    broken = np.clip((wake+.25)*4, 0, 1) * np.clip(1-wake*.23, 0, 1)
    drift = (.025+.067*e.rumble+.35*broken)*np.sin(9*u+4*t+st["roof"]*16)
    place = np.where(up, u, u+drift)
    n = (3, 5, 4)[scene] if s.drops else 3 + 2*turn
    house = np.abs(place*n-2*np.rint(place*n/2))
    # Three chords of the truss make the crown and shoulders of each gable.
    width = .22 + .22*(st["roof"]>.045) + .13*(st["roof"]>.105)
    panes = (house < width) & st["facade"]
    street = np.where(front, 1., np.where(st["side"], .55*busy, .26+.2*busy)).astype(np.float32)
    rooms = .44+.56*(np.cos(np.round(place*n/2)*2.6 + beat//4 + turn)>0)
    add(rgb, c["brick"], panes*up*street*rooms*(.52+.36*busy))
    add(rgb, c["pane"], (house<.16)*st["facade"]*up*street*(.2+.65*e.air))
    add(rgb, c["water"], panes*~up*street*(.46+.52*e.rumble)*(1-.8*broken))

    # Bass pushes the mirrored window rows out from the waterline.
    height = np.abs(y + .04*np.sin(4*x+t))
    arch = .22 + .51*e.rumble
    row = (height < arch) & (height > .08) & ((height*4 + .28*turn)%1 < .54)
    bank = post * np.where(front, 1., .46*busy)
    add(rgb, c["brick"], bank*row*up*(.32+.5*busy))
    add(rgb, c["water"], bank*row*~up*(.45+.5*busy))
    # Kick sends a pair of crests apart, each one reflected in the lower rail.
    radius = .06 + 1.24*st["kick"]
    dist = np.where(post, height, np.abs(u-.22*(1-2*answer)))
    crest = np.clip((.16 - np.abs(dist-radius))*14, 0, 1)
    add(rgb, c["foam"], crest*(post|~up)*busy*np.where(front,.84,.42))
    for leaf in st["leaves"]:
        leaf[0] += dt
        age, hand = leaf
        pos = .91 - 1.32*age + .12*np.sin(6*age)
        fall = np.where(post, np.abs(y-pos+.21*hand*x), np.abs(u-hand*(age-1.1)))
        add(rgb, c["leaf"], np.clip((.13-fall)*17,0,1)*(post | (~up & (age>1.1))) *
            np.clip((1.95-age)*2,0,1)*(.25+.72*busy)*np.where(front,1.,.42))
    st["leaves"] = [v for v in st["leaves"] if v[0]<2]

    # The bow, then foam, then broken copper reflections.
    if s.since < 15:
        hull = np.abs(wake-.15-.42*y)
        add(rgb, c["pane"], (y<.15)*np.clip((.33-hull)*10,0,1))
        foam = (np.cos(11*wake+4*y)>.06) * broken
        add(rgb, c["foam"], foam*(y<.09)*(.62+.38*st["grain"]))
        add(rgb, c["brick"], up*front*(np.abs(x)>.82)*launch*.55*(~post))
    rgb *= alive * s.light * (.44+.56*min(1.,max(0.,s.togo/8))) * (.82+.28*s.storm+.36*launch-.2*h.shine)

    # A warm headlight and its shorter, rippled reflection.
    beam = np.abs(place-lamp)
    lit = np.clip((.14+.09*h.level-beam)*23,0,1)
    flare = max(h.level, np.exp(-4*st["light"]))
    add(rgb, c["lamp"], lit*front*~post*np.where(up,1.,.49)*( .36+1.16*flare)*s.hero_light*alive)
    output[st['keep']] = rgb
