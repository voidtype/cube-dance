"""MAH. A petrol rope tangles itself into eight knots. The shout hauls a sulphur
end out of a front knot, then the bass winds it tighter. The clap cracks a loop
like a whip. As the knots choke down to a single strand, a white blade drops
from the lintel to the floor. The severed ropes recoil, leaving forked ends
that keep trying to reach each other. Cut it again to split it sideways."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "F1 - MAH", "artist": "", "bpm": 129.86, "seconds": 338}
SWATCHES = {"rope": "#00ba83", "deep": "#006958", "pull": "#e1ff05", "knife": "#edfff5"}
KNOBS = {"twist": Knob(1., .5, 1.8), "reach": Knob(1., .45, 1.38)}
PADS = {"yank": Pad("fire", "pull"), "slice": Pad("fire", "knife")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    # Follow each winding across the three faces of the corner, then
    # along the four individual strands of the truss.
    u = np.abs(x) - np.abs(z)
    v = (2*np.abs(y) - np.abs(x) - np.abs(z))*.58
    az = np.arctan2(v, u)
    front = z > .73
    runs = []
    for start, finish in ((3,7), (7,5), (5,1), (1,3)):
        i, d = cube.route(start, finish)
        runs.append((i, d, g.lane[i].astype(np.float32)))
    return dict(h=Hero("voice", 485, 1110), score=Score(), g=g, x=x, y=y,
                front=front, rear=(z < -.73),
                diagonal=(x*y>0), lace=cube.diagonals,
                weight=np.where(front, 1., .36).astype('f'),
                phase=(az+g.arm*14).astype("f"), strand=g.lane.astype('f'), runs=runs,
                coil=np.zeros(8, 'f'), strain=np.zeros(8, 'f'), clock=0.,
                cut=99., cuts=0, whips=[], pulls=[], hand=0, snap=0,
                kick=9., pitch=.5, since=9., low=0., start=0)


def dye(rgb, tone, a, ids=None):
    j = np.flatnonzero(a > .01)
    if len(j):
        rgb[j if ids is None else ids[j]] += tone * a[j, None]


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(h=Hero("voice",485,1110), pulls=[], whips=[], cut=99., cuts=0,
                  clock=0., kick=9., since=9., low=0., start=0, hand=0, snap=0)
        st["coil"].fill(0)
        st["strain"].fill(0)
    g, h = st["g"], st["h"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        st["start"] = e.beats
    if s.drop or f.pad["slice"].pressed:
        st.update(cut=0., cuts=st["cuts"]+1, pulls=[], whips=[])
    cut = st["cut"]
    st["cut"] += dt
    split = st["cuts"] > 0 and (s.calm < 6 or cut < 12)
    open_ = min(1., max(0., (10-cut)*.5))
    n = e.beats-st["start"]
    flip, across = n//8 % 2, n//16 % 2
    act = (s.scene + int(split)) % 3
    go = max(s.drive, open_)
    st["clock"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["since"] += dt
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.17))
    low = st["low"]
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.2 and st["since"]>.28) or f.pad["yank"].pressed:
        st["hand"] = (st["hand"] + (3 if flip else 1))%4
        k = (0,2,1,3)[st["hand"]] if act == 0 else st["hand"]
        st.update(since=0., pitch=h.pitch, pulls=st["pulls"][-2:]+[[k,0.,h.pitch]])
        st["strain"][(3,7,5,1)[k]] = 1.
    if e.snap:
        st["snap"] ^= 1
        origin = (3,5) if st["snap"] ^ flip else (7,1)
        st["whips"] = st["whips"][-1:]+[[origin[across],0.]]
    # The knots turn at different rates. Tightening straightens the
    # loose strands into parallel turns just before they are severed.
    tense = max(0., min(1., 1-s.togo/16))
    st["strain"] *= np.exp(-dt/.65)
    st["coil"] += dt * f.knob["twist"] * (1+2.7*go+4*low) * (
        np.array([.64,-1.,-.83,1.32,-1.24,.86,1.1,-.76])*(1-tense)+tense)
    close = st["strain"][g.near]
    radius = g.arm
    phase = st["phase"] + st["coil"][g.near] + 3*close
    if act == 2:
        phase += 1.8*np.sin(6*g.across+st["clock"])
    weave = np.sin(phase + .56*np.sin(phase*2+radius*9))
    size = .47+.16*go-.16*low-.18*close-.12*tense
    # One diagonal bears the load. On the return stroke the other
    # two knots are visible only as crossed strands.
    bearing = st["diagonal"] == bool((n//(2 if act == 1 else 4)+flip)%2)
    knots = (st["front"] & (bearing | st["lace"] | (open_>.3))) | (
        st["rear"] & st["lace"] & (bearing | (open_>.3)) & (go>.55))
    rope = knots & (radius < size) & (weave > (.38-.19*go-.46*open_))
    wet = np.clip((weave-.5)*2,0,1)
    power = st["weight"]*(.65+.32*go+.4*open_)*(1-.28*h.shine)
    dye(rgb,c["rope"],rope*power*(.5+.5*wet))
    dye(rgb,c["deep"],(weave<-.78)*(radius<size+.05)*power*bearing*st["front"])
    # Kicks stamp two bights into the floor. The bass drags a coil up
    # the posts, opening a dark hole in the centre of each loop.
    t = st["kick"]
    if t < 1:
        ring = np.abs(radius - (.18+.86*t))
        dye(rgb,c["pull"], (ring<.15)*(st["y"]<-.72)*(~st["rear"])*st["weight"]*(1-t)*(.35+.7*go))
    loop = st["y"]*(np.sign(st["x"]) if across else 1.)
    gap = np.abs(loop-(1-2*flip)*(.63-1.16*low))
    dye(rgb,c["rope"], (gap<.235)*(gap>.066)*g.post*(st["front"] | (open_>.3))*st["weight"]*(.33+.67*go))
    for w in st["whips"]:
        w[1] += dt
        d = g.gaps[:,w[0]]*2-.16-2*w[1]
        dye(rgb,c["pull"],(np.abs(d)<.11)*(~st["rear"])*(1-.75*w[1])*(.28+.68*go)*st["weight"])
    st["whips"] = [w for w in st["whips"] if w[1]<1.15]
    # Before the cut, striped rope stretches between the knots.
    # Afterwards each end kicks back and unfurls into separate fibres.
    edge = ~g.corner
    if not split:
        lay = np.sin(10*radius+st["strand"]*4+st["clock"]*(1-2*flip))
        active = st["front"] & ((g.post == bool(flip)) | (bearing & (go>.45)))
        active |= (~st["front"]) & (~st["rear"]) & (st["diagonal"] == bool(across)) & (go>.6)
        dye(rgb,c["rope"],edge*active*(lay>.53-.15*low)*power)
    else:
        delay = .36*(1-st["y"]) if st["cuts"]%2 else .36*(1-st["x"])
        recoil = np.maximum(0,cut-delay)
        gap = .52*(1-np.exp(-recoil*3))*(1+.37*np.sin(5*recoil)*np.exp(-recoil))
        tip = 1-gap+.22*(st["strand"]-.5)+.16*np.sin(st["clock"]*3+g.near)-.18*e.thump
        slack = tip-radius
        dye(rgb,c["rope"],edge*(slack>0)*(st["front"] | bearing)*(st["strand"]<.45+.22*open_)*power)
        dye(rgb,c["pull"],edge*(np.abs(slack)<.09)*(~st["rear"])*st["weight"]*(.73+.35*open_))
    if cut < 1.35:
        height = st["y"] if st["cuts"]%2 else st["x"]
        blade = np.abs(height-1.05+2.25*cut)
        dye(rgb,c["knife"],(blade<.32)*st["weight"]*(g.post | (np.abs(st["x"])<.35) | f.cube.diagonals))
    rgb *= s.light*(1-.79*tense)
    for hand in st["pulls"]:
        k, age, pitch = hand
        hand[1] += dt
        i, d, strand = st["runs"][k]
        reach = min(.93,(.42+.49*pitch)*f.knob["reach"])
        head = reach*(1-np.exp(-age*8))*(1-.55*max(0.,age-.5))
        r = head - (1-d if across else d) + .085*(strand-.5)
        bright = max(0.,1-age/1.35)*s.hero_light*(1-.55*tense)
        dye(rgb,c["pull"],(r>-.075)*(r<.32)*bright,i)
        dye(rgb,c["knife"],(np.abs(r)<.047)*bright,i)
    st["pulls"] = [a for a in st["pulls"] if a[1]<1.35]
    rgb *= min(1.,.17+3*f.energy)
