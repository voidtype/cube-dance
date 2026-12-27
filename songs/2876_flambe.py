"""Firestarter at a tableside flambé. The rasp scrapes a match across
the box under a tilting copper pan. A bottle tips further on each call.
The match goes in and the blue flame rolls up the front and over the lip
of the ceiling. It burns orange as the snare tosses the pancake, showing
its pale underside on every flip. Later the pans split and trade places."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Firestarter (Andy C Remix)", "artist": "The Prodigy", "bpm": 174.0, "seconds": 232}
SWATCHES = {"gas": "#0546ff", "blue": "#53ceff", "copper": "#dc4909",
            "syrup": "#ff8500", "tip": "#ffe7c3", "head": "#ff2604"}
KNOBS = {"proof": Knob(1., .35, 1.55), "height": Knob(1., .45, 1.4)}
PADS = {"strike": Pad("fire", "head"), "toss": Pad("fire", "syrup")}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    across = abs(x)<abs(z)
    top = np.flatnonzero(cube.rails & (y>0))
    rim = np.flatnonzero(cube.posts)
    floor = np.flatnonzero(cube.rails & (y<0))
    edge = np.flatnonzero(cube.rails & (y<0) & across & (z>0))
    caps = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(), hero=Hero("voice", 320, 890), x=x, y=y, z=z, rim=rim,
                floor=floor, top=top, edge=edge, caps=caps, flat=np.where(across,x,z),
                grain=g.grain, tube=(g.lane.astype(np.float32)-.5), cross=cube.diagonals,
                clock=0., heat=0., kick=9., slap=9., strike=9., flip=9., pour=0.,
                batch=0, start=0, hand=1, width=.8, lean=0., burn=99., toss=1.)


def light(rgb, i, colour, value):
    a = np.flatnonzero(value>.009)
    j, amount = i[a], value[a].astype(np.float32)
    for k in range(3):
        rgb[j, k] += colour[k]*amount


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice", 320, 890), clock=0., heat=0., kick=9., slap=9.,
                  strike=9., flip=9., pour=0., batch=0, start=0, hand=1, lean=0., burn=99.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    st["clock"] += b
    st["strike"] += b
    st["burn"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["slap"] = 0. if e.snap else st["slap"]+b
    st["flip"] += b/st["toss"]
    st["heat"] += (e.rumble-st["heat"])*(1-np.exp(-b/.13))
    if s.drop:
        st.update(batch=s.drops, start=e.beats, burn=0., flip=9., pour=0.)
        if f.track and f.track.phrase:
            st["batch"] = sum(p.kind=="chorus" and (a==0 or f.track.phrases[a-1].kind!="chorus")
                              for a,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15*s.span)
    if f.pad["strike"].pressed:
        st["burn"] = 0.
    n = e.beats-st["start"]
    act = (s.scene+st["batch"])%4
    opposite = 1 if n//8%2 else -1
    split = (st["batch"]%2==0) ^ bool(n//16%2)
    age = st["burn"]
    burst = np.clip((10-age)*.5, 0., 1.)
    go = max(s.drive, burst)
    t, low, kick, slap = st["clock"], st["heat"], st["kick"], st["slap"]
    if h.note or s.drop or f.pad["strike"].pressed:
        st.update(hand=-st["hand"], strike=0., width=.92+.83*h.pitch)
        if not burst:
            st["pour"] = min(1., st["pour"]+.14)
    st["pour"] *= np.exp(-b/12)
    st["lean"] += ((.21+.22*low)*np.sin(t*.81)+.16*e.thump*opposite-st["lean"])*(1-np.exp(-b/.22))
    if (e.snap and age>1.3 and st["flip"]>.84 and go>.4) or f.pad["toss"].pressed:
        st.update(flip=0., toss=1.55 if act in (0, 3) else 1.)
    flip = min(1., st["flip"])
    arc = 4*flip*(1-flip)*f.knob["height"]
    rasp = max(np.exp(-st["strike"]/.52), h.level)
    x, y, z = st["x"], st["y"], st["z"]
    syrup, copper, tip, red = c["syrup"], c["copper"], c["tip"], c["head"]
    # Syrup crawls, then splits into two fat splashes kicked out from under the pan.
    i = st["floor"]
    u = st["flat"][i]
    depth = np.where(z[i]>.7, .40, .69)*(abs(x[i])>abs(z[i]))
    pool = abs(u-.48*np.sin(t*.62+.76*z[i]+low))
    light(rgb, i, copper, (pool<.13+.23*low)*depth*(.29+.75*low))
    if kick<1.:
        d = abs(abs(u)-(.09+kick*1.35))
        light(rgb, i, red, (d<.18)*depth*go*(1-.48*kick))
        light(rgb, i, syrup, (d<.085)*go*depth)
    # At the top one shoulder of a bottle dips ever further. Its stream
    # falls faster as the tension rises. A clap smacks the handle outwards.
    i = st["top"]
    u = st["flat"][i]
    depth = np.where(z[i]>.7, 1., .54*(z[i]>0))
    bottle = (st["batch"]%2==0)
    amount = max(e.lift, st["pour"])
    neck = (1 if bottle else -1)*u
    reach = .71-.58*amount
    light(rgb, i, c["gas"], (neck>reach)*(z[i]>.75)*(1-burst)*.71)
    light(rgb, i, c["blue"], (abs(neck-reach)<.085)*(z[i]>.75)*(1-burst))
    if slap<.88:
        cut = abs(abs(u)-1.42*slap)
        light(rgb, i, syrup, (cut<.18)*go*depth*(1-slap*.7))
        light(rgb, i, tip, (cut<.09)*go*depth*(1-slap))
    # The pan is a tilted disc. The bright lip changes sides as the
    # pancake turns. A second pan catches it on the opposite tilt.
    i = st["rim"]
    front = z[i]>0
    right = x[i]>0
    depth = np.where(front, 1., .44*burst)
    base = -.34+.14*np.sin(.63*t)+x[i]*st["lean"]+.085*z[i]-.25*e.thump
    plane = y[i]-base
    light(rgb, i, copper, (abs(plane)<.13+.075*low)*depth)
    light(rgb, i, tip, (abs(plane+.16)<.054)*depth*.78)
    turn = x[i]*opposite*np.sin(2*np.pi*flip)*.48
    toss = arc*(1.04 if not split else np.where(right, .58, 1.21))
    disc = abs(plane-toss-turn)
    light(rgb, i, syrup if flip>.51 else tip, (disc<.13+.046*low)*depth*(.73+.25*go))
    if not burst:
        drip = (right==bottle) & front & (plane>.24)
        drops = (y[i]*2+t*(1. if act<2 else 1.5))%1
        light(rgb, i, c["blue"], drip*(drops<.08+.39*amount)*(.34+.58*amount))
    # Flame travels up from the copper lip, then curls from the corners
    # onto the ceiling. Different truss tubes flick their tips independently.
    gas = np.clip((6.-age)/2.4, 0., 1.)
    fire = max(burst, go*(.19+.78*s.storm) if st["batch"] else .08*go)
    fuel = f.knob["proof"]
    lean = st["tube"][i]*.42+.11*np.sin(8*y[i]+9*t+4*st["tube"][i])
    breathe = np.sin(3*t+x[i]*(1.5 if split else .24)+2*z[i])
    rise = (.30+.45*low+.42*e.thump+.22*breathe+.60*burst)*fuel
    if age<1.1:
        rise = (.52+min(1.35,age*2.3))*fuel
    edge = plane-rise+lean
    tongue = (plane>.18) & (edge<0) & (edge>-.31-.29*burst)
    root = (plane>.16) & (plane<.33)
    light(rgb, i, c["gas"], (root+.82*tongue*gas)*depth*fire)
    light(rgb, i, red, tongue*(1-gas)*depth*fire)
    light(rgb, i, c["blue"] if gas>.4 else syrup, (abs(edge)<.085)*depth*fire)
    i = st["top"]
    u = st["flat"][i]
    far = 1-abs(u) if not split else .5*(1-u*opposite)
    curl = far+.14*st["tube"][i]-.48-.39*np.sin(t*2.19+z[i])-.23*low
    if age<1.75:
        curl = far-max(0.,age-.37)*1.22
    blaze = (abs(curl)<.135+.13*burst)*fire*np.where(z[i]>.7, 1., .61*(z[i]>-.12))
    light(rgb, i, c["gas"] if gas>.4 else red, blaze)
    light(rgb, i, c["blue"] if gas>.4 else syrup, (abs(curl)<.075)*blaze)
    # Crossed teeth grin up through the flying pancake.
    i = st["caps"]
    teeth = (y[i]<0) & st["cross"][i]
    light(rgb, i, tip, teeth*min(1.,arc)*.74)
    light(rgb, i, c["blue"] if gas>.4 else red, (y[i]>0)*(~st["cross"][i])*fire)
    light(rgb, i, syrup, (y[i]>0)*st["cross"][i]*go*e.air*(x[i]*opposite>0))
    rgb *= s.light*(.19+.81*np.clip(s.togo/8, 0, 1))*(1-.26*rasp)

    # The vocal strike stays white at the tip, with a ragged sulphur tail.
    i = st["edge"]
    u = x[i]*st["hand"]
    pos = -.78+st["width"]*(1-(1-min(1.,st["strike"]*1.76))**2)
    wake = pos-u
    power = s.hero_light
    light(rgb, i, red, (abs(wake)<.24)*(.66+.34*rasp)*power)
    light(rgb, i, tip, (abs(wake)<.125)*rasp*1.28*power)
    light(rgb, i, syrup, (wake>.2)*(wake<.89)*(st["grain"][i]>.32)*rasp*power)
    rgb *= min(1., f.energy*4)
