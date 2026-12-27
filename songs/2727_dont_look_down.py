"""A white storm lamp picks its way over a broken ochre bridge. One kick,
one step. The bass pulls down on both ropes and the snare tips a board off
the edge. At the drop the deck unzips from the far end, bottle green rings
fall away below it and the lamp swings by one rope. On the return crossing
the anchor breaks on the other bank and a second lamp comes looking for it."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Don't Look Down", "artist": "Break, Calyx, TeeBee", "bpm": 174.0, "seconds": 341}
SWATCHES = {"hemp": "#dc7819", "wood": "#ffbf56", "wick": "#fff6dc",
            "well": "#008152", "lip": "#26ecc0"}
KNOBS = {"swing": Knob(1.,.4,1.3), "depth": Knob(1.,.45,1.5)}
PADS = {"slip": Pad("fire","wood"), "rescue": Pad("hold","wick")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Project the sag on the two front posts. Both ropes turn the
    # corners into the depth rails on top, sharing the front deck.
    top = np.flatnonzero((y>.73)&(z>-.73)&~cube.posts)
    u = np.where(z[top]>.735,x[top],np.sign(x[top])*(1.82-z[top]))
    braid = ((y[top]+np.maximum(abs(x[top]),z[top]))>1.77) & ~cube.corners[top]
    post = np.flatnonzero(cube.posts)
    front = np.flatnonzero(z>.74)
    # Signed distance round the visible rim from the middle of the roof.
    walk = np.where(cube.posts,1.82-y,np.where(y>0,abs(x),3.64-abs(x)))
    walk[cube.corners] = np.where(y[cube.corners]>0,.91,2.73)
    bottom = np.flatnonzero((y<-.73)&~cube.posts)
    # Displace the centre of the well toward the audience. Rings cross
    # the front beam in two places then part down the side beams.
    distance = np.hypot(x[bottom],z[bottom]-.73)
    return dict(hero=Hero("lead",355,1310),score=Score(),
                top=top,u=u,braid=braid,step=np.floor((u+2.65)*3.2).astype(int),
                slat=((u+2.65)*3.2)%1<.65, knot=cube.diagonals[top],
                post=post,x=x[post],y=y[post],z=z[post],
                front=front,walk=walk[front]*np.sign(x[front]),outer=z[front]>.89,
                bottom=bottom,d=distance,near=z[bottom]>.66, cross=cube.diagonals[bottom],
                bank=x[bottom]>0, t=0.,base=0,trip=0,foot=0,step_at=-.69,
                lamp=-.69,from_pos=-.69,move=9.,fall=9.,note=9.,throw=0.,
                side=1,low=0.,sink=0.,pendulum=0.,pitch=.4,age=99.)


def add(rgb,j,c,p):
    live = np.flatnonzero(p>.007)
    rgb[j[live]] += p[live,None]*c


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",355,1310),t=0.,base=0,trip=0,foot=0,step_at=-.69,
                  lamp=-.69,from_pos=-.69,move=9.,fall=9.,note=9.,throw=0.,
                  side=1,low=0.,sink=0.,pendulum=0.,pitch=.4,age=99.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["t"] += dt
    if s.drop:
        trip = s.drops
        if f.track and f.track.phrase:
            trip = max(trip,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15))
        st.update(trip=trip,base=e.beats,age=0.,pendulum=0.,sink=0.,throw=0.)
    n = e.beats-st["base"]
    age,t = st["age"],st["t"]
    st["age"] += dt
    trip = st["trip"]
    other = trip>0 and trip%2==0
    act = (s.scene+trip)%4
    collapse = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,.65*s.storm,collapse)
    suspended = bool(trip and (collapse or (go>.45 and act in (1,3))))
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.16))
    low = st["low"]
    st["move"] += dt
    st["fall"] += dt
    st["note"] += dt
    if h.note or (h.on and st["note"]>.32 and abs(h.pitch-st["pitch"])>.21):
        st.update(note=0.,pitch=h.pitch)
        st["throw"] += .16+.2*h.pitch
    if e.kick or s.drop:
        st["foot"] += 1
        step = st["foot"]%10
        st["from_pos"] = st["lamp"]
        st["step_at"] = (min(step,10-step)-2.5)*.31
        st["move"] = 0.
    if e.snap or f.pad["slip"].pressed or s.drop:
        st.update(fall=0.,side=-st["side"])
    k,fall = st["move"],st["fall"]
    kick = np.exp(-k/.41)
    snap = np.exp(-fall/.56)
    shine = max(h.level,np.exp(-st["note"]/.53))
    st["lamp"] = st["from_pos"]+(st["step_at"]-st["from_pos"])*(1-max(0.,1-k*3.1)**2)
    # Every eighth beat changes which rope takes the weight. Three
    # irregular gaps in the deck stay missing until the opposite crossing.
    j,u = st["top"],st["u"]
    cross = u if (n//8+other)%2 else -u
    plank = (st["step"]+3*(n//16))%11
    sound = (plank!=2)&(plank!=6)&(plank!=7)
    board = sound & st["slat"]
    tip = st["lamp"]
    bend = abs(u-tip)
    far = abs(u)>1.05
    hanging = .085 if suspended else 1.
    survive = (cross+2.6)>min(5.3,age*2.45) if age<3 else sound
    if age<3:
        hanging = 1.
    bridge = (.65+.28*go)*np.where(far,np.where(cross>0,.53,.14),1.).astype(np.float32)
    rope = st["braid"] & ((abs(cross)<1.4)|(cross>0)) & (sound | far)
    add(rgb,j,c["hemp"],rope*bridge*(.31+.25*low)*(.31+.69*hanging))
    add(rgb,j,c["wood"],board*bridge*survive*hanging*(.58+.23*kick))
    add(rgb,j,c["hemp"],st["knot"]*(.39+.36*low)*(.26+.74*hanging))
    # Footfall kicks the planks either side of the boot into the air.
    jump = abs(bend-.8*min(1.,k*1.55))
    add(rgb,j,c["wood"],(jump<.145)*bridge*max(0.,1-k)*(.48+.27*go))
    if age<2.3:
        add(rgb,j,c["wick"],(abs(cross+2.6-age*2.45)<.23)*.79)
    # The broken end of each rope hangs down the post. The falling board
    # shows ochre face then black edge twice on its way past.
    j,x,y,z = st["post"],st["x"],st["y"],st["z"]
    front = z>0
    side = x*st["side"]>0
    weight = np.where(front,1.,.32).astype(np.float32)
    sag = .68-.7*low-.28*kick+.19*np.sin(t*1.13+x*2.4)
    knots = (np.cos(20*(y-sag))>.13)
    loose = (y>sag)&(knots | ((abs(x)+abs(z))>1.89))
    add(rgb,j,c["hemp"],loose*weight*(.63+.27*kick)*(.47+.53*go))
    board_at = .76-1.42*fall**2
    spin = .055+.22*abs(np.cos(2*np.pi*fall))
    plank = abs(y-board_at)<spin
    add(rgb,j,c["wood"],plank*side*weight*(.6+.43*snap))
    add(rgb,j,c["wick"],(abs(y-board_at)<.07)*side*front*(.36+.52*snap))
    # The bass lowers a stack of elliptical waterlines into the shaft.
    # Widest on impact. The last few strata tighten as they recede.
    st["sink"] += dt*(.16+.48*low+.21*kick+.23*collapse)*f.knob["depth"]
    sink = st["sink"]
    exposed = max(collapse,go*(.79 if trip else .21))
    if exposed>.07:
        wave = (y*1.18+sink+.18*x+.14*z)
        edge = wave-np.floor(wave)
        width = .17+.10*low+.08*collapse
        below = (y<.47 if suspended else y<-.05)
        add(rgb,j,c["well"],(edge<width)*below*exposed*weight*1.37)
        add(rgb,j,c["lip"],(edge<.08)*below*exposed*weight*(.45+.24*kick))
        j,d = st["bottom"],st["d"]
        green = np.where(st["near"],1.,.48).astype(np.float32)
        radius = d*(1.45+.54*(act==2)) + sink
        if other:
            radius = d*1.78-sink+.26*st["bank"]
        band = radius-np.floor(radius)
        ridge = (band<.16+.13*low+.13*collapse)
        add(rgb,j,c["well"],ridge*exposed*green*1.56)
        add(rgb,j,c["lip"],(band<.10)*exposed*green*(.64+.32*collapse))
        add(rgb,j,c["lip"],st["cross"]*exposed*(.18+.43*kick))
        if collapse:
            add(rgb,j,c["lip"],(abs(band-.66)<.085)*collapse*green*.83)
    # Suppress the ravine during the last two bars. The lamp goes out last.
    dim = .22+.78*min(1.,max(0.,s.togo/8))
    rgb *= dim*s.light*(1-.17*shine)
    j,p = st["front"],st["walk"]
    if suspended:
        # A pendulum projected onto the square front rim. Down is the
        # join at +3.64 and -3.64. A note pushes the bob through the arc.
        impulse = st["throw"]*(1-np.exp(-dt/.24))
        st["throw"] -= impulse
        st["pendulum"] += dt*(.71+.35*low+.23*other)+impulse
        arc = min(2.98,(1.82+.52*low+.52*collapse)*f.knob["swing"])
        centre = (1 if other else -1)*arc*np.cos(st["pendulum"])
        line = np.where(p>0,p-3.64,p+3.64)
        gap = abs(line-centre)
        cord = (line*centre>0)&(abs(line)>abs(centre))&st["outer"]
        add(rgb,j,c["hemp"],cord*dim*s.light*.48)
    else:
        st["throw"] = 0.
        gap = abs(p-tip)
    light = (.55+.45*dim)*s.hero_light
    # Keep black air around the globe, even over the bright boards.
    rgb[j[(gap<.38)&(gap>.19)]] *= .07
    add(rgb,j,c["wood"],np.clip(1-gap/(.29+.07*shine),0,1)*light*.70)
    add(rgb,j,c["wick"],(gap<.105+.079*shine)*light*(.64+.53*shine))
    if (other and suspended) or f.pad["rescue"].held:
        small = abs(p+tip)
        add(rgb,j,c["wick"],(small<.12+.08*kick)*light*(.45+.42*kick))
    rgb *= min(1.,.18+3.6*f.energy)
