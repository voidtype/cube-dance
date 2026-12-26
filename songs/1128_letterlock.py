"""An ivory letter folds itself into a lock. Its cut margin threads the
front posts on the snare, goes over the lintel and disappears into the back.
The kick slams brass jaws into the floor. A black wax seal with a burning
rim clamps one fold at the drop, then two opposite folds, then all four.
The growl plays the teeth of the lock, buckling the bars and striking cobalt
sparks off the blade. Only the broken fold remains in the quiet passage.
"""
import numpy as np
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Lock In", "artist": "DC Breaks", "bpm": 174.0, "seconds": 315}
SWATCHES = {"paper": "#ffd998", "brass": "#ff7105", "cobalt": "#103aff",
            "arc": "#54cfff", "wax": "#df2103"}


def setup(cube):
    a = Place(cube)
    x,y,z = cube.xyz.T/1.3
    deep = ~a.post & ~a.corner & (np.abs(z)<.771)
    cross = ~a.post & ~a.corner & ~deep
    face = (z>.76) & ~deep
    # Unwrap a staple-shaped path. The corner faces are the bevels of the bend.
    track = []
    for sign in (1,-1):
        u = sign*x
        along = np.where(a.post, np.where(u<0, y+.77, 4.19-y), 2.48+u)
        along = np.where(a.corner, np.where(u<0,1.54,3.42)+.39*(y-.77)+.32*(u-np.sign(u)*.77),along)
        along = np.where(deep, np.where(u<0,1.52,3.44)+.78-z,along)
        m = np.flatnonzero((face & (a.post | ((y>0) & (~a.corner | (z>.997))))) | (deep & (y>0) & (u<0)))
        track.append((m,along[m],deep[m]))
    # Radial cut through the dense lacing of each front corner.
    seals = []
    for corner in (3,5,7,1):
        d = a.gaps[:,corner]*2
        i = np.flatnonzero(d<.84)
        seals.append((i,d[i],a.grain[i]))
    return dict(score=Score(),growl=Hero("bass",66,310),track=track,seals=seals,
                x=x,y=y,z=z,face=face,post=a.post,cross=cross,deep=deep,corner=a.corner,
                lace=cube.diagonals,grain=a.grain,side=x>0,dist=np.abs(x),
                time=0.,kick=8.,snap=8.,bite=0.,bass=0.,tooth=0.,cuts=[],hand=0,locks=0,step=0)


def put(rgb,tone,power,i=None):
    w = np.asarray(power,dtype=np.float32)
    if i is None:
        for k in range(3):
            rgb[:,k] += w*tone[k]
    else:
        for k in range(3):
            rgb[i,k] += w*tone[k]


def render(f,rgb):
    st,c = f.state,f.colour
    h = st["growl"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if f.discontinuity:
        st.update(time=0.,kick=9.,snap=9.,bite=0.,bass=0.,cuts=[],hand=0,locks=0,step=0,tooth=0.)
    st["time"] += dt
    t = st["time"]
    if s.drop:
        st["locks"] = s.drops
        if f.track and f.track.phrase:
            rising = 0
            chorus = False
            for phrase in f.track.phrases:
                if phrase.time > f.track.phrase.time:
                    break
                rising += int(phrase.kind=="chorus" and not chorus)
                chorus = phrase.kind=="chorus"
            st["locks"] = max(s.drops,rising)
    locks = st["locks"]
    impact = min(1.,max(0.,(13-s.since)*.25))
    live = min(1.,f.energy*3.4+.09)
    quiet = bool(f.track and f.track.phrase and f.track.phrase.kind in ("intro","down"))
    go = max(impact,s.drive,.79*e.drive)
    if quiet:
        go *= .25
    # Ratchet one notch on each new growl. Pitch sets the depth of the bite.
    st["bass"] += (min(1.,.7*e.rumble+.58*h.level)-st["bass"])*(1-np.exp(-dt*8))
    bass = st["bass"]
    if h.note:
        st["step"] = (st["step"]+1)%5
        st["bite"] = 1.
    st["bite"] *= np.exp(-dt*2.5)
    st["tooth"] += (h.pitch-st["tooth"])*(1-np.exp(-dt*10))
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap or s.drop else st["snap"]+dt
    k,r = st["kick"],st["snap"]
    bar = (int(s.since) if locks else e.beats)//8
    flip = (bar//2+locks)%2
    if e.snap or s.drop:
        st["hand"] ^= 1
        st["cuts"].append((t,st["hand"]^flip))
        if s.drop or (locks>=2 and bar%4==2):
            st["cuts"].append((t,1^st["hand"]^flip))
    side,face,post = st["side"],st["face"],st["post"]
    x,y,z = st["x"],st["y"],st["z"]
    cross,deep = st["cross"],st["deep"]
    # Intro and breakdown. The floor sheet hinges up opposite posts, and
    # folds smaller with each turn until the snare can cut the strip free.
    folded = .5-.5*np.cos(np.pi*t/8)
    height = -.74+1.36*folded
    if go<.67:
        page = (cross & face & (y<0) & (st["dist"]<.76-.45*folded)) | (deep & (y<0) & (z>folded-.52))
        fold = post & face & (np.abs(y-height*(1-2*side.astype(np.float32)))<.24)
        put(rgb,c["paper"],(page|fold)*(.65-.43*go))
        put(rgb,c["brass"],st["lace"]*(y<0)*face*(.35+.35*bass))
    # Two opposing jaws with a notch cut into each one.
    gap = .09+.45*min(1.,k*1.65)**2
    jaw = np.abs(st["dist"]-gap)
    foot = cross & (y<0) & (face | (impact>.3))
    put(rgb,c["brass"],foot*(jaw<.21+.14*bass)*go*(.57+.38*e.thump))
    put(rgb,c["paper"],foot*(jaw<.063)*go*.87)
    if k<1.25:
        slam = (1-k/1.25)**1.4*go
        bolt = (deep & (y<0) & (np.abs(z-.88+1.77*k)<.45)) | (post & face & (np.abs(y+.79-1.66*k)<.22))
        put(rgb,c["brass"],bolt*slam)
        put(rgb,c["wax"],st["lace"]*(y<0)*face*slam*.88)
    # A strip driven right through the slot. The cut tapers into an ivory point.
    st["cuts"] = [p for p in st["cuts"][-4:] if t-p[0]<1.68]
    for when,way in st["cuts"]:
        age = t-when
        i,u,back = st["track"][way]
        tip = .83+age*3.48
        tail = tip-u
        knife = np.clip(1.16-tail*.72,0,1)*(tail>0)
        light = (.25+.75*go)*max(0.,min(1.,(1.68-age)*2))
        put(rgb,c["paper"],knife*light*(1-.5*back),i)
        put(rgb,c["arc"],(np.abs(tail)<.105)*light,i)
    if r<1.:
        catch = st["lace"] & (y>0) & face & (side==st["hand"])
        put(rgb,c["paper"],catch*go*(1-r)**2*.69)
    # Clamp the sealed folds. Punch the centre out of everything under the wax.
    if locks and go>.4:
        count = 1 if locks==1 else 2 if locks==2 else 4
        for n in range(count):
            i,d,grain = st["seals"][(n+2*(bar%2))%4]
            rad = .32+.09*bass+.058*impact+.065*np.sin(np.pi*t+n)
            rgb[i] *= np.clip((d-rad+.05)*24,0,1)[:,None]
            rim = np.abs(d-rad)
            put(rgb,c["wax"],(rim<.084)*(.76+.24*impact),i)
            put(rgb,c["brass"],(rim<.035)*(.60+.39*impact),i)
            if r<.9:
                spark = (np.abs(d-rad-.52*r)<.17) & (grain>.55)
                put(rgb,c["arc"],spark*(1-r),i)
    if impact:
        # The catches close from above and stay down for the first two bars.
        plates = st["lace"] & (y>0) & ~face
        put(rgb,c["cobalt"],plates*impact*.87)
        put(rgb,c["brass"],deep*(z>.14)*(y>0)*impact*.72)
    dim = .24+.76*min(1.,max(0.,s.togo/8))
    rgb *= live*dim*s.light*(1-.19*h.shine)
    # The teeth snap to a new spacing on the bass, sliding against each
    # other in opposite directions. A snare wrenches one row out of true.
    if go>.1:
        spacing = (1.9,2.5,1.42,2.1)[(s.scene+locks)%4]
        slip = .085*np.sin(18*t)*st["bite"]+.32*st["tooth"]+.115*st["step"]
        skew = np.where(side ^ bool(flip),1.,-1.).astype(np.float32)
        pattern = y*spacing+skew*slip+.27*max(0.,1-r*2)
        cut = np.abs(pattern-np.round(pattern))
        active = post & (face | ((side==bool(bar%2)) & (bar%4<2)) | (impact>.2))
        wide = .092+.109*bass+.05*impact
        teeth = active & (cut<wide)
        light = live*go*s.hero_light*dim
        put(rgb,c["cobalt"],teeth*light*(.65+.62*bass))
        put(rgb,c["arc"],teeth*(cut<.065)*light*(.34+.72*st["bite"]))
        # The upper bolt lurches sideways under the same strain.
        key = cross & (y>0) & (face | (impact>.2)) & (np.abs(x-(slip-.4)*skew)<.19+.21*bass)
        put(rgb,c["cobalt"],key*light*(.61+.52*h.level))
