"""Zaga Dan. The MC works a pair of black pinking shears around the
front of a bolt of cloth. Gold points meet at every syllable. The kick
feeds red cloth, the snare pulls the green selvedge the other way.
The first drop unzips the whole pattern into two matching sawtooth
edges. On the second the other end is cut at the same time, leaving
diamonds at the corners. In the break only the uncut fold hangs down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Zaga Dan", "artist": "L-Side/MC GQ", "bpm": 172.0, "seconds": 279}
SWATCHES = {"red": "#ff1003", "green": "#05cc46", "gold": "#ffa100", "steel": "#fff0b8"}
KNOBS = {"teeth": Knob(5., 3., 8.), "jaw": Knob(1., .5, 1.6)}
PADS = {"snip": Pad("fire", "steel"), "twin": Pad("hold", "green")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Distance in edges measured clockwise from the top left.
    vertical = abs(x)>abs(y)
    a = np.where(vertical, np.where(x>0, 1.5-y*.5, 3.5+y*.5),
                 np.where(y>0,.5+x*.5,2.5-x*.5))
    # Offset the four cords on the truss so their ends form a tooth.
    radial = np.maximum(abs(x),abs(y))
    cord = ((abs(z)>.905)*2+(radial>.905).astype(int))
    front = np.flatnonzero(z>.76)
    back = np.flatnonzero(z<-.76)
    roll = np.flatnonzero(abs(z)<=.76)
    return dict(score=Score(), voice=Hero("voice",305,770), face=front, back=back, roll=roll,
                u=a[front], v=a[back], cord=cord[front], corner=cube.corners[front],
                cross=cube.diagonals[front], low=y[roll]<0, right=x[roll]>0,
                deep=(.76-z[roll])/1.52, start=0, feed=0., slack=0., count=0, clock=0.,
                cut=0., gap=9., kick=9., snare=9., flip=1, accent=0., spool=0.)


def put(rgb,i,tone,amount):
    j = np.flatnonzero(amount>.01)
    if j.size:
        rgb[i[j]] += tone*amount[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(voice=Hero("voice",305,770), start=0, feed=0., slack=0., count=0,
                  clock=0., cut=0., gap=9., kick=9., snare=9., flip=1, accent=0., spool=0.)
    h = st["voice"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats, feed=0., slack=0., count=0, cut=0., spool=0.)
    n = e.beats-st["start"]
    scene = (s.scene+max(0,s.drops-1))%4
    zig = 1 if n//8%2==0 else -1
    twin = f.pad["twin"].held or (s.drops>=2 and s.storm>.5 and n//16%2==0)
    fast = s.since<8
    go = max(s.drive, min(1.,max(0.,(10-s.since)/2)))
    st["clock"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snare"] = 0. if e.snap or s.drop else st["snare"]+b
    if e.kick:
        st["slack"] += .098*zig
    if e.snap:
        st["flip"] *= -1
    st["feed"] += (st["slack"]-st["feed"])*(1-np.exp(-b/.13))
    st["spool"] += b*(.035+.13*go)*(.5+e.rumble)
    st["gap"] += b
    # Every new consonant starts a new cut. During the first two bars
    # the two blades are carried once round the cube by the downbeats.
    if h.note or f.pad["snip"].pressed or s.drop:
        st["count"] += 1
        st["gap"] = 0.
        st["accent"] = h.pitch
        if not fast:
            st["cut"] = (st["cut"]+zig*(1 if h.pitch>.37 else .5))%4
    if fast:
        st["cut"] = (s.since*(.5 if s.drops==1 else -.75))%4
    strike = np.exp(-st["gap"]/.38)
    snap = np.exp(-st["snare"]/.46)
    kick = np.exp(-st["kick"]/.52)
    push = st["feed"]
    i,u,l = st["face"],st["u"],st["cord"]
    dist = (u-st["cut"]+2)%4-2
    if twin:
        dist = (dist+1)%2-1
    # Pinking leaves complementary halves. The gap travels through the
    # truss thickness one cord at a time. Bass stretches the tooth pitch.
    teeth = round(f.knob["teeth"])+(scene==2)-(scene==3)
    pitch = teeth+(.65*e.rumble if scene==1 else 0.)
    split = (.02+.105*s.storm+.082*snap)*f.knob["jaw"]
    fold = np.where(l<2, -1., 1.).astype(np.float32)
    if scene==3:
        fold *= np.where((u//1)%2==0,1.,-1.)
    offset = push+.042*(l%2)+fold*split
    if scene==2:
        offset += st["spool"]*fold
    elif scene==1:
        offset += .12*np.sin(st["clock"]*.92+u*3.14)
    if fast:
        offset += fold*.075*min(3.,s.since)
    tooth = ((u+offset)*pitch)%1
    hem = tooth < (.31+.12*e.rumble+.055*go)
    # Cloth hangs from the current corner in the quiet passages.
    awake = max(.12,go,s.storm*.83)
    hanging = (abs(dist)<.72+.24*h.level) | ((u>3) & (u<3.85))
    bolt = hem*(hanging | (awake>.38))
    weight = (.50+.31*go+.17*fast)*(1-.21*strike)
    a = bolt*weight
    gold = (tooth<.034+.033*e.air) & (l%2==0)
    swap = ((u.astype(int)+n//16)%2==1) if scene in (1,3) else False
    red = (fold>0)^swap^((u>=1)&(u<2))
    put(rgb,i,c["red"], a*red*~gold*(.7+.35*kick))
    put(rgb,i,c["green"], a*~red*~gold*(.66+.46*snap))
    put(rgb,i,c["gold"], a*gold)
    # Two lines of binding peel away into the depth of the frame.
    j,d = st["roll"],st["deep"]
    low,rt = st["low"],st["right"]
    bundle = np.where(low,d,1-d)
    wind = (bundle*3-st["spool"]*3+rt*.5)%1
    put(rgb,j,c["red"], (wind<.08+.08*e.rumble)*go*(.46+.4*e.rumble))
    put(rgb,j,c["gold"], (abs(d-min(1.,st["kick"]*1.6))<.21)*low*kick*go*1.25)
    put(rgb,j,c["green"], (abs(d-min(1.,st["snare"]*1.9))<.28)*~low*snap*go*1.35)
    # Two foot pedals and the counterweight above them are solid shapes,
    # visible even when the face is down to the last row of stitching.
    foot = abs(u-2.5)
    top = abs(u-.5)
    put(rgb,i,c["red"],(foot<.06+.42*kick)*(.05+.91*kick)*go)
    put(rgb,i,c["green"],(abs(top-.38*(1-snap))<.14)*(.05+.74*snap)*go)
    if s.storm>.45:
        j,w = st["back"],st["v"]
        strips = ((w*teeth-st["spool"]*zig)%1 < (.24 if fast else .11))
        put(rgb,j,c["red"],strips*(.35+.3*e.rumble)*go)
        put(rgb,i,c["gold"],st["cross"]*(.26+.45*e.rumble)*go)
    rgb *= s.light*(.16+.84*min(1.,max(0.,s.togo/8)))

    # Black wedge, lined with two bright cutting edges. The opening
    # depends on how far the blade is from the pivot across the truss.
    mouth = (.075+(.12+.057*l)*(1-strike))*f.knob["jaw"]
    delta = abs(dist)-mouth
    jaw = abs(delta)<.087+.036*st["accent"]
    rgb[i] *= np.where(delta<.21,.02,1.)[:,None]
    power = (.62+.26*h.level+.26*strike)*s.hero_light
    put(rgb,i,c["gold"],jaw*power)
    put(rgb,i,c["steel"],(abs(delta)<.056)*power*(.65+.48*strike))
    rgb *= min(1.,.22+3.3*f.energy)
    # Give the moving blades a warm brass finish even in a double cut.
    np.minimum(rgb[:,0],.86,out=rgb[:,0])
    np.minimum(rgb[:,1:],.54,out=rgb[:,1:])
