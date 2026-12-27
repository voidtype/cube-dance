"""Five ash-grey weekdays up on the lintel. Each shout knocks one sideways.
Two shaggy bell dancers stamp at the door, one rust and one bone. Friday
finally falls on the drop and they take turns leaping up to the roof, their
brass bells flying sideways. Next time they jump together and swap coats."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Weekends!!! (feat. Sirah)", "artist": "Skrillex, Sirah", "bpm": 119.98, "seconds": 285}
SWATCHES = {"ash":"#7a8295", "rust":"#fa3603", "bone":"#ffebcf",
            "brass":"#ffac03", "clank":"#fff8ad", "coal":"#82210a"}
KNOBS = {"jump":Knob(1,.4,1.35), "shag":Knob(1,.28,1.8)}
PADS = {"ring bells":Pad("fire","brass"), "swap coats":Pad("toggle","bone")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    lane = np.zeros(cube.n, np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    post = np.flatnonzero(cube.posts)
    lintel = np.flatnonzero(cube.rails & (z>.78) & (y>0))
    floor = np.flatnonzero(cube.rails & (z>.78) & (y<0))
    bells = np.flatnonzero(cube.rails & (abs(z)<=.78))
    trim = np.flatnonzero(cube.corners & (z>0))
    # The five silhouettes have a round head, a pinched neck and a long coat.
    cell = np.clip((x[lintel]*3+2.5).astype(int),0,4)
    return dict(hero=Hero("voice",310,880),score=Score(),post=post, y=y[post], left=x[post]<0,
                near=z[post]>0, lane=lane[post], lintel=lintel, cell=cell,
                dx=x[lintel]-(cell-2)/3, tilt=lane[lintel], floor=floor, x=x[floor],
                bells=bells,z=z[bells],high=y[bells]>0,trim=trim,top=y[trim]>0,
                cross=cube.diagonals[trim],right=x[trim]>0,grain=cube.rng.random(len(post)).astype(np.float32),
                day=np.full(5,99.), shout=9., ring=9., kick=9., snap=9., beat=9., time=0.,
                low=0., start=0, next=0, foot=0, count=0, pitch=.5)


def add(rgb,i,col,a):
    j = np.flatnonzero(a>.016)
    rgb[i[j]] += a[j,None]*col


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",310,880),shout=9.,ring=9.,kick=9.,snap=9.,beat=9.,
                  start=0,next=0,foot=0,count=0,low=0.,time=0.)
        st["day"].fill(99.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    for key in ("shout","ring","kick","snap","beat","time"):
        st[key] += dt
    st["day"] += dt
    if s.drop:
        st.update(start=e.beats, count=s.drops, next=0, shout=0., ring=0.)
        st["day"][:] = [.83,.74,.61,.46,0.]
        if f.track and f.track.phrase:
            st["count"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n,t = e.beats-st["start"],st["time"]
    answer,mirror,act = n//8%2,n//16%2,n//32%4
    weekend = max(0.,min(1.,(12-s.since)/3))
    go = max(s.drive,weekend)
    together = st["count"]>=2 and s.since<16
    if e.beat or s.drop:
        st["beat"] = 0.
    if e.kick or s.drop:
        st.update(kick=0.,foot=1-st["foot"])
    if e.snap:
        st["snap"] = 0.
    if e.snap or f.pad["ring bells"].pressed or (e.beat and weekend):
        st["ring"] = 0.
    if h.note or (h.on and st["shout"]>.38 and abs(h.pitch-st["pitch"])>.21):
        st.update(shout=0.,pitch=h.pitch)
        if s.since>1:
            # Hold Friday until the chorus is due.
            target = st["next"] % (4 if s.togo<16 else 5)
            st["day"][target] = 0.
            st["next"] = target+1
    st["low"] += (min(1.,e.rumble)-st["low"])*(1-np.exp(-dt/.085))
    bass,kick,snap,ring = st["low"],st["kick"],st["snap"],st["ring"]
    yell = max(h.level,np.exp(-st["shout"]/.38))
    # Two parabolas. The waiting dancer crouches for takeoff. Their
    # weight and the length of the trailing fur follow the growling bass.
    phase = min(1.,st["beat"] if weekend else kick)
    arc = 4*phase*(1-phase)
    who = n%2 if weekend else st["foot"]
    left = st["left"]
    flying = (left==bool(who)) | together
    jump = arc*np.where(flying,1.,.18+.22*mirror)
    if act==1 and not weekend:
        jump = np.where(flying,arc,1-arc)*.74
    centre = -.43+.08*np.sin(t*1.5+3*left)+jump*(.54+.36*go+.35*weekend)*f.knob["jump"]
    centre += (.16+.14*answer)*np.exp(-snap/.27)*np.where(left,1.,-1.)
    y,lane,i = st["y"],st["lane"],st["post"]
    length = .32+.21*go+.24*bass+.06*weekend
    v = y-centre
    # The upper hem stays sharp. Each lock of hair drags a different
    # distance below the belt, with black cuts that change as they land.
    ripple = np.sin(lane*12+5*t+.8*np.sign(lane)*bass+v*7)
    fringe = f.knob["shag"]*(.23*lane+.18*ripple+.21*jump)
    coat = (v<length*.79) & (v>-length-fringe)
    hair = np.clip(.66+.32*ripple+.22*st["grain"],0,1)
    hem = (v<-.17) & (np.sin(28*v+lane*10-3*t)<-.29)
    light = np.where(st["near"],1.,.05+.27*go+.09*weekend)
    light *= np.where(st["near"] | (left==bool(answer)),1.,.11)
    glow = (.49+.28*go+.23*weekend+.23*e.thump)*light
    white = left ^ bool(mirror) ^ f.pad["swap coats"].active ^ bool(together and n%4>=2)
    if act==3:
        white = white ^ (v<0)
    body = coat & (abs(v)>.218) & ~hem
    add(rgb,i,c["rust"],body*~white*glow*hair*1.23)
    add(rgb,i,c["bone"],body*white*glow*hair*.77)
    add(rgb,i,c["coal"],coat*hem*light*.11)
    # Brass belt with a black slot and a hard clapper. The snare sends
    # the bells flying from the two fronts along the side rails.
    clank = np.exp(-ring/.43)
    belt = abs(v-.057*lane)<.084+.062*bass+.063*clank
    add(rgb,i,c["brass"],belt*(.69+.29*clank)*light)
    add(rgb,i,c["clank"],(abs(v+.055)<.045)*light*(.28+.55*clank))
    r,z = st["bells"],st["z"]
    gap = abs(z-.79+ring*(2.25+answer*.54))
    add(rgb,r,c["brass"],(gap<.265)*(1-.53*min(1.,ring))*(.51+.33*go))
    add(rgb,r,c["clank"],(gap<.075)*(.45+.27*go))
    # A bell caught on the upper rail sets the corners ringing.
    if ring<.72:
        j = st["lintel"]
        swing = abs((st["cell"]-2)/3+st["dx"])
        add(rgb,j,c["brass"],(abs(swing-.79+ring)<.12)*(.75-ring))
    # Heels stamp inward in the dust, followed by the other foot.
    r,x = st["floor"],st["x"]
    d = abs(abs(x)-.8+kick*(1.52 if not mirror else 2.38))
    add(rgb,r,c["rust"],(d<.34)*(.62+.52*go))
    add(rgb,r,c["brass"],(d<.12)*(.43+.39*go))
    dust = np.sin(x*15+5*bass+t*3.5)>.14
    add(rgb,r,c["coal"],dust*(.32+.84*bass)*go)
    r = st["trim"]
    stamp = np.where(st["top"], max(e.crack,arc*weekend),max(e.thump,weekend*(1-arc)))
    add(rgb,r,c["rust"],st["cross"]*stamp*(.44+.38*go))
    add(rgb,r,c["brass"],(~st["cross"])*(st["right"]==bool(who))*stamp*go*.80)
    rgb *= s.light
    # Weekdays above. A voice pushes one over, leaving an empty space.
    # The day lands below in gold before slowly climbing back into line.
    i,cell = st["lintel"],st["cell"]
    age = st["day"][cell]
    tilt = np.clip(age*2.8,0,1)
    lean = np.clip((2.45-age)*1.8,0,1)*tilt
    dx = abs(st["dx"]-.104*lean*st["tilt"])
    up = np.clip((age-1.32)*1.3,0,1)
    grey = (dx<.071+.016*st["tilt"])*up*(1-.75*weekend)
    add(rgb,i,c["ash"],grey*(.59+.31*go)*s.hero_light)
    falling = (dx<.118)*(1-np.clip(age/.74,0,1))
    add(rgb,i,c["clank"],falling*(.98+.42*yell)*s.hero_light)
    idx = np.clip((x*3+2.5).astype(int),0,4)
    fallen = st["day"][idx]
    add(rgb,st["floor"],c["bone"],(fallen>.32)*(fallen<1.18)*(abs(x-(idx-2)/3)<.093)*.76*s.hero_light)
    if weekend:
        gap = abs(abs(st["dx"])-.095*arc)
        add(rgb,i,c["brass"],(gap<.055)*weekend*(.64+.18*yell))
    rgb *= (.22+.78*min(1.,s.togo/8))*min(1.,.22+3*f.energy)
