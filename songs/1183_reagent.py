"""Fred V & Grafix through a pair of safety goggles. The lead spits violet
drops at the glass. They pool at the brows and run down the rims, one eye
wiped clean then the other. The bass bulges the lenses. At the bang they
fill with lime and the strap recoils. The next explosion blows them apart."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Goggles", "artist": "Fred V & Grafix", "bpm": 174.0, "seconds": 259}
SWATCHES = {"uv": "#6811ff", "spit": "#ed77ff", "lime": "#acff02", "glass": "#12aa78", "glint": "#ebffb4"}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    face = np.flatnonzero(z > .75)
    # Signed distance around each eye, from inner brow to outer cheek.
    u,v = np.abs(x[face]),y[face]
    arc = np.where(v>0,u,4-u)
    arc[cube.posts[face]] = 2-v[cube.posts[face]]
    strap = np.flatnonzero(z <= .75)
    band = np.where(z[strap] < -.75,2+1-np.abs(x[strap]),1-z[strap])
    band[cube.posts[strap]] = 2+np.abs(y[strap][cube.posts[strap]])
    return dict(score=Score(), lead=Hero("lead",295,795), face=face,
                x=u, y=v, left=x[face]<0, arc=arc, grain=a.grain[face],
                strap=strap, along=band, under=y[strap]<0, corner=cube.corners[strap],
                side=x[strap]<0, tick=0., count=0, eye=False, drops=[], wash=9., kick=9.,
                bass=0., wipe=False, dirt=np.zeros(2))


def paint(rgb,idx,c,intensity):
    hit = np.flatnonzero(intensity>.008)
    rgb[idx[hit]] += c*intensity[hit,None]


def render(f,rgb):
    st,c = f.state,f.colour
    h = st["lead"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if f.discontinuity:
        st.update(tick=0.,count=0,drops=[],wash=9.,kick=9.,bass=0.,dirt=np.zeros(2))
    if s.drop:
        st.update(tick=0.,count=0,drops=[])
        st["dirt"][:] = 0
    elif e.beat:
        st["count"] += 1
    st["tick"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["wash"] += dt
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-dt*7))
    bass = st["bass"]
    step = st["count"]//8
    mode = (step//4+s.drops)%4
    pop = min(1.,max(0.,(11-s.since)/3))
    drive = max(pop,s.drive)
    quiet = f.track and f.track.phrase and f.track.phrase.kind in ("intro","outro")
    if quiet:
        drive *= .34
    live = min(1.,(5.8 if quiet else 3.5)*f.energy)
    room = min(1.,max(0.,s.togo/8))
    light = live*s.light*(.26+.74*room)
    if e.snap:
        st["wash"] = 0.
        st["wipe"] = not st["wipe"]
        st["dirt"][int(st["wipe"])] *= .16
    if h.note:
        st["eye"] = not st["eye"] if mode != 2 else h.pitch > .5
        st["drops"] = st["drops"][-4:] + [[0.,st["eye"],.16+.74*h.pitch,.58+.46*h.pitch]]
        st["dirt"][int(st["eye"])] = 1.
    st["dirt"] *= np.exp(-dt/3.)
    # Two rounded apertures share the bridge. Keep the seal black between
    # the glass and the purple outer lip even when the lenses are flexing.
    x,y,left,face = st["x"],st["y"],st["left"],st["face"]
    clock = st["tick"]
    bend = (.052+.06*drive)*np.sin(clock*np.pi/(2 if step%2 else 4))
    centre = .475 + bend*(1 if mode in (0,3) else (2*left-1))
    lift = .12*np.sin(clock*np.pi/4)*(1-2*left) if mode == 3 else .025
    if s.drops == 2:
        centre += pop*.21*np.sin(min(1.,s.since/4)*np.pi)
    lens = ((x-centre)*1.92)**2 + ((y-lift)*1.02)**2
    radius = .72 + .28*bass + .12*e.thump + .09*drive
    line = np.abs(lens-radius)
    rim = np.clip((.125+.078*drive-line)*16,0,1)*(x>.17)
    wet = np.where(left,st["dirt"][1],st["dirt"][0])
    wash = st["wash"]
    swipe = 1.15-2.35*wash
    wiped = left == st["wipe"]
    film = np.where(wiped & (y>swipe) & (wash<1),.18,1.)
    paint(rgb,face,c["uv"],rim*(.61+.34*wet)*light*film*(1-pop))
    if quiet:
        # Two sharp reflections turn towards the dish even in the long soft coda.
        gleam = np.abs(st["arc"] - (.74+.42*np.sin(clock*np.pi/6)))
        paint(rgb,face,c["spit"],np.clip((.15-gleam)*20,0,1)*light*.9)
    inside = (np.abs(lens-radius+.38)<.065) & (x>.25) & (left==st["eye"])
    paint(rgb,face,c["glass"],inside*(.35+.28*bass)*drive*light)
    if wash<1.08:
        # A hand wipes down the selected lens. Fling the drops off the sides.
        blade = np.clip((.22-np.abs(y-swipe-.56*(x-.5)))*12,0,1)
        paint(rgb,face,c["glint"],blade*wiped*(x>.135)*light*(.26+.46*drive))
        paint(rgb,face,c["uv"],blade*~wiped*(x>.135)*light*drive*.72*(step%2))
    # The kick compresses the strap into its buckles and sends a ripple back.
    r,strap = st["along"],st["strap"]
    age = st["kick"]
    if age<1.55:
        path = 2.65*age+.12
        band = np.clip((.405-np.abs(r-path))*6,0,1)
        paint(rgb,strap,c["uv"],band*(st["under"]==(step%2==1))*drive*light)
        ripple = np.clip((.34-np.abs(np.abs(y)-1.45*age))*8,0,1)
        paint(rgb,face,c["lime"],ripple*(x>.71)*light*drive*.48)
    if drive>.42:
        # The elastic holds a standing wave. Each bass note tightens the violet knots.
        phase = (r*(2+mode%2)-.16*np.sin(clock*np.pi/2)-.34*st["under"])
        knot = np.abs(phase-np.rint(phase)) < .045+.087*bass
        alternate = (st["side"] != st["under"]) if step%4<2 else ~st["corner"]
        paint(rgb,strap,c["uv"],knot*alternate*light*drive*(.53+.36*bass))
        fleck = (np.abs(r-1.)<.17) & (st["under"]==(step%2==0))
        paint(rgb,strap,c["glint"],fleck*e.air*light*.64)
    if pop:
        # Lime flood with a moving black pupil in each lens. The second
        # bang opens from the bridge, the last from both outer temples.
        pupil = .46+.32*np.cos(np.pi*s.since/2)
        iris = np.abs(lens-pupil) if s.drops != 2 else np.abs(x-pupil)
        flood = (iris>.3) & (lens<1.56) & (x>.185) & (lens>.62)
        paint(rgb,face,c["lime"],flood*light*pop*.59)
        recoil = np.abs(r-(1.4+.96*np.cos(np.pi*s.since))) < .40
        paint(rgb,strap,c["lime"],recoil*light*pop*.44)

    # Each onset has its own trajectory. Pin to the upper edge, then accelerate
    # round the bend. A broken tail of beads follows the thick moving head.
    arc = st["arc"]
    for drop in st["drops"]:
        t,eye,at,speed = drop
        drop[0] += dt
        if wash<.9 and eye==st["wipe"] and t>wash:
            drop[0] += dt*3
        pos = at+max(0.,t-.18)**2*speed*(.21+.54*drive)
        dd = pos-arc
        tail = (dd>.12)&(dd<.55)&(st["grain"]>.63)
        blob = np.clip((.155+.055*np.exp(-t*5)-np.abs(dd))*18,0,1)
        tone = c["spit"] if t<.48 else c["uv"]
        paint(rgb,face,tone,(blob+.31*tail)*(left==eye)*(x>.105)*min(1.,max(0.,2.9-t))*live*s.hero_light)
    st["drops"] = [q for q in st["drops"] if q[0]<3.4]
