"""Two see-through push pencils. Each syllable advances one violet refill in its sleeve.
Kick the coral plungers, squeeze the refills together with the bass, spit the old
points out sideways on the snare. In the break the two nibs hang in the dark.
At the drop the whole load shoots out, around the bends into the other pencil.
The second time the tips meet and draw double strokes back to back."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Push (feat. Andrew Wyatt) - René LaVice Remix", "artist": "A-Trak, Andrew Wyatt, René LaVice", "bpm": 173.0, "seconds": 221}
SWATCHES = {"berry": "#7822ff", "button": "#ff3954", "wax": "#ff8d53", "point": "#ffe4b9"}
KNOBS = {"refill": Knob(1., .58, 1.4), "stroke": Knob(1., .45, 1.4)}
PADS = {"push": Pad("fire", "point"), "nose to nose": Pad("hold", "button")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = z > .7
    # Each sleeve starts on a post and bends into the next beam. Use a
    # continuous coordinate at the mitre to let the point round it intact.
    u = np.where(cube.posts, y, np.sign(y)*(.91+(.91-np.abs(x))))
    u[cube.corners] = np.sign(y[cube.corners])*.91
    right = x>0
    face = np.flatnonzero(front)
    sides = np.flatnonzero(cube.rails & (abs(z)<.7) & (abs(x)>.72))
    rear = np.flatnonzero((z<-.7) & ~cube.corners)
    return dict(hero=Hero("voice",285,760), score=Score(), face=face, sides=sides, rear=rear,
                # Opposite hands and parallel hands
                across=(u[face]*np.where(right[face],-1.,1.)).astype(np.float32),
                parallel=u[face], hand=right[face],
                side=(.7-z[sides])/1.4, high=y[sides]>0,
                back=np.where(cube.posts[rear],y[rear],x[rear]), backpost=cube.posts[rear],
                click=8., thud=8., spit=8., slide=0., n=0, t=0., start=0, flip=False, low=0.)


def put(rgb,i,tone,a):
    j = np.flatnonzero(a>.005)
    rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(click=8.,thud=8.,spit=8.,slide=0.,n=0,t=0.,start=0,flip=False,low=0.,
                  hero=Hero("voice",285,760))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["t"] += dt
    if s.drop:
        st.update(start=e.beats, n=0, slide=0., second=False)
    beat = e.beats-st["start"]
    block = beat//8
    if s.drop and f.track and f.track.phrase:
        st["second"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.15) >= 2
    double = s.drops>=2 or (s.drops>0 and st.get("second",False))
    drive = max(s.drive, .68*s.storm)
    launch = np.clip((11-s.since)/3,0.,1.)
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.14))
    low = st["low"]
    st["thud"] = 0. if e.kick or s.drop else st["thud"]+dt
    st["spit"] += dt
    if e.snap:
        st["flip"] = not st["flip"]
        st["spit"] = 0.
    st["click"] += dt
    if h.note or f.pad["push"].pressed or s.drop:
        st["click"] = 0.
        st["n"] += 1
    st["slide"] += (st["n"]-st["slide"])*(1-np.exp(-dt/.105))
    punch = np.exp(-st["thud"]/.38)
    mark = max(np.exp(-st["click"]/.42), h.level*.65)
    # Swap which end writes, then move both plungers to the same end.
    act = (s.scene+int(double))%3
    pair = (block//2%2 == 1) ^ double or f.pad["nose to nose"].held
    i = st["face"]
    u = st["parallel"] if pair else st["across"]
    if (block%2 and act!=2) or f.reverse:
        u = -u
    hand = st["hand"] == (st["n"]%2)
    moving = np.where(hand,1.,.44).astype(np.float32)
    # One click moves one refill even in the pause. A held vowel draws it out.
    advance = (st["slide"]%5)/5
    reach = .08+.63*advance+.30*h.pitch+.18*h.level
    reach += (.23+.11*(act==1))*np.sin(st["t"]*.62)*drive
    if launch:
        reach = reach*(1-launch)+launch*(.47+1.26*abs(np.cos(s.since*np.pi/(2 if double else 4))))
    tip = reach + .24*punch*f.knob["stroke"] - (.35-.25*launch)*(1-moving)
    gap = tip-u
    base = -1.53+.52*punch*f.knob["stroke"]+.18*low
    piston = (u>base-.26)&(u<base+.12)
    sleeve = (gap>.18)&(u>base+.15)
    depth = (.38+.62*drive)
    strength = (.48+.37*drive+.25*launch)
    put(rgb,i,c["button"],piston*(.66+.42*punch)*strength)
    # Separate ratcheting cartridges in the transparent barrel.
    spacing = .36 if act!=2 else .48
    index = u/spacing-st["slide"]-.33*low - (1.8*min(10.,s.since) if s.drops else 0.)
    tooth = index-np.floor(index)
    fill = (.32+.18*low+.055*launch)*f.knob["refill"]
    cells = sleeve & (tooth<fill)
    put(rgb,i,c["berry"],cells*(.54+.39*low+.26*launch)*strength)
    put(rgb,i,c["wax"],sleeve*(tooth<.075)*strength*.77)
    # The back holds spare leads in two racks, one rack pulled out by the bass.
    j,d = st["rear"],st["back"]
    rack = (st["backpost"] == bool((block+act)%2))
    width = .18+.19*low
    fill = (abs(d+.24*np.sin(.7*st["t"]))<width)
    put(rgb,j,c["berry"],fill*rack*drive*(.38+.23*low))
    if launch or (s.storm>.6 and act==2):
        put(rgb,j,c["button"],(~rack)*(np.abs(d)<.5)*max(launch,.58)*.75)
    # Ejected points. The snap pushes a bright nib down two guides,
    # the other pair of guides carry the return stroke.
    j,d = st["sides"],st["side"]
    lag = st["spit"]*1.32-d
    fresh = st["high"]==st["flip"]
    tail = np.clip(1-lag/.54,0,1)*(lag>=0)
    put(rgb,j,c["wax"],tail*fresh*(.23+.77*drive))
    put(rgb,j,c["point"],(abs(lag)<.076)*fresh*drive)
    travel = (d*2.1+.5*st["slide"]+st["t"]*(.26+.45*drive))%1
    put(rgb,j,c["berry"],(~fresh)*(travel<.26+.25*low)*depth*.83)
    if launch:
        put(rgb,j,c["button"],fresh*(travel>.52)*launch*.95)
    build = .25+.75*np.clip(s.togo/8,0,1)
    rgb *= s.light*build*(1-.16*mark)
    # Polished conical collar, sharp point and short mark left on the paper.
    stroke = (gap<-.10)&(gap>-.18-(.10+.40*mark)*f.knob["stroke"])
    lit = s.hero_light*(.56+.44*build)
    put(rgb,i,c["button"],stroke*mark*lit)
    put(rgb,i,c["wax"],((gap>.015)&(gap<.19))*(.5+.44*moving)*lit)
    put(rgb,i,c["point"],(abs(gap)<.075+.066*mark)*(.56+.79*mark*moving)*lit)
    rgb *= min(1.,.20+3.6*f.energy)
