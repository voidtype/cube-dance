"""The Thing. Plaster bends under hurried feet. At every word the feet
stop and two amber eyes peer out. Bass bows the ceiling, kicks shake dust
out of the studs and claps score three claw marks. A foot breaks through,
then a violet possum hangs by its tail. Eleven more follow. Later drops
send them scrambling sideways, upside down and finally nose to nose."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Thing (feat. Vinny Z)", "artist": "Robbie Rivera, ring Vinny Z", "bpm": 125.0, "seconds": 322}
SWATCHES = {"plaster": "#dfd9ff", "eyes": "#ff7900", "fur": "#9723fe",
            "tail": "#5015bd", "claw": "#ffc774"}
KNOBS = {"scurry": Knob(1., .42, 1.9), "whiskers": Knob(1., .6, 1.45)}
PADS = {"peek": Pad("fire", "eyes"), "let go": Pad("fire", "fur")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    roof = np.flatnonzero((y>.78)&~cube.posts)
    beam = np.flatnonzero((z>.78)&(y>.78))
    posts = np.flatnonzero(cube.posts)
    facing = np.where(z>.75,1.,.39).astype(np.float32)
    # Unwrap each of the twelve beams separately. Along each one the
    # possum can hang from either end or rush to the other.
    edges = []
    for a,m in ((3,2),(7,2),(3,4),(1,4),(3,1),(7,1),
                (1,1),(5,1),(2,2),(6,2),(2,4),(0,4)):
        j,d = cube.route(a,a^m)
        inside = ~cube.corners[j]
        edges.append((j[inside],d[inside].astype(np.float32)))
    # Group identical poses into one array, with the first four entries
    # reserved for the two front posts and their crossbars.
    numbers = np.concatenate([np.full(len(j),p,np.int32) for p,(j,d) in enumerate(edges)])
    run = np.zeros(cube.n,np.float32)
    for r in cube.runs:
        run[r] = cube.rng.random()
    return dict(score=Score(), voice=Hero("voice", 300, 1400), roof=roof, beam=beam,
                ledge=x[beam], lintel=x[roof], near=z[roof]>.78,
                outer=((y>.93)|cube.diagonals)[roof], plaster=facing[roof]*(z[roof]>-.31),
                lip=np.flatnonzero((y>.78)&(z>.76)&cube.corners),
                group=numbers, index=np.concatenate([j for j,d in edges]),
                along=np.concatenate([d for j,d in edges]), who=np.arange(12),
                delay=np.array([.0,.62,1.21,1.62,2.,2.26,2.59,2.93,3.26,3.55,3.95,4.3],np.float32),
                leg=posts, down=(1-y[posts])*.5, right=x[posts]>0, front=z[posts]>0,
                hair=run[posts], grit=cube.rng.random(posts.size).astype(np.float32), edges=edges,
                pace=np.array([1.,.84,.75,1.25,.6,.91,1.12,.69,1.34,1.21,.78,.52],np.float32),
                move=0., foot=9., scratch=9., peek=9., fall=99., start=0,
                side=1, scene=0, family=0., rumble=0., offset=0., place=0.)


def bar(d,w):
    return np.clip((w-abs(d))*90+.5,0,1)


def eyes(rgb,j,d,c,size,amount):
    pair = abs(d)-.103*size
    iris = bar(pair,.059*size)
    pupil = bar(pair,.013*size)
    rgb[j] *= (1-.96*bar(d,.212*size))[:,None]
    rgb[j] += (iris*(1-.92*pupil)*amount)[:,None]*c["eyes"]
    rgb[j] += (bar(pair+.025*size,.01)*amount)[:,None]*c["claw"]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",300,1400), foot=9.,scratch=9.,peek=9.,fall=99.,
                 start=0,side=1,scene=0,family=0.,rumble=0.,offset=0.,place=0.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["let go"].pressed:
        v.update(fall=0.,start=e.beats,place=0.,side=1,scene=max(1,s.drops))
        if s.drop and f.track and f.track.phrase:
            v["scene"] = max(s.drops,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                                      for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1))
    else:
        v["fall"] += b
    age = v["fall"]
    n = e.beats-v["start"]
    act = (v["scene"]-1+n//32)%4
    grab = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,grab)
    v["foot"] = 0. if e.kick or s.drop else v["foot"]+b
    v["scratch"] = 0. if e.snap else v["scratch"]+b
    if e.snap:
        v["side"] *= -1
    v["rumble"] += (e.rumble-v["rumble"])*(1-np.exp(-b/.18))
    low = float(v["rumble"])
    v["peek"] += b
    if h.note or f.pad["peek"].pressed:
        v["peek"] = 0.
        v["offset"] = (.18+.31*h.pitch)*(1 if v["place"]<0 else -1)
    stare = max(h.level*.76,1-min(1.,v["peek"]*1.34))
    # Little bursts of running with a still interval after each word.
    pace = f.knob["scurry"]*(.21+.81*go+.52*low)*(not f.freeze)
    v["move"] += b*pace*(.08 if v["peek"]<.37 else 1.)*(-1 if f.reverse else 1)
    v["offset"] *= np.exp(-b/.46)
    v["place"] = float(.68*np.sin(v["move"]*1.73)+.09*np.sin(v["move"]*4.3))
    at = v["place"]
    target = max(grab, min(1.,s.storm*1.38)*go if s.drops else 0.)
    v["family"] += (target-v["family"])*(1-np.exp(-b/.82))
    full = max(grab,v["family"])
    # The shadow removes light from an unbroken white rim. The rear of
    # the rim is one strip deep. It peels back when the ceiling gives way.
    i = v["roof"]
    hole = bar(v["lintel"]-at,.32+.29*low+.18*stare)*v["near"]
    bow = (v["outer"] | ((abs(v["lintel"]-at)<.88*low)&v["near"]))
    roof = bow*(1-hole)*v["plaster"]*(.51+.21*low)
    rgb[i] += (roof*(1-.87*full))[:,None]*c["plaster"]
    j = v["leg"]
    y,near = v["down"],v["front"]
    # Kicks loosen a parcel of dust, initially on the side the animal
    # just left. A second parcel starts lower on the opposite side.
    k = v["foot"]
    if k<1.55:
        start = (v["right"]==(at<0))
        d = y-.75*k*k+.18*v["hair"]-.19*(~start)
        chalk = bar(d,.128+.069*low)*(.36+.64*(v["grit"]>.55))
        rgb[j] += (chalk*(.34+.64*go)*near*(1-.65*full))[:,None]*c["plaster"]
    # The snare scratches three raking lines on a stud. They also
    # give away the first paw through the plaster.
    a = min(v["scratch"],age)
    if a<1.12:
        q = y-.62*a
        marks = bar(q,.033)+bar(q-.106,.027)+bar(q-.21,.025)
        hit = near & ((v["right"]==(v["side"]>0)) | (age<1.25) | (n//8%2==1))
        rgb[j] += (marks*hit*(1-a*.79)*(.65+.54*go))[:,None]*c["claw"]
    # A striped tail stays hooked over each beam. The first animal
    # drops head first. Its eleven relations arrive in a quick cascade.
    if age<2.4:
        # Violet shoulders jam in the two broken corners before the body
        # falls. Leave three white claws uncovered on each front post.
        fall = min(1.,(2.4-age)*.85)
        rgb[v["lip"]] += c["fur"]*fall
        span = .36+.26*min(1.,age)
        sleeve = np.clip((span-y)*18,0,1)*near*fall
        rgb[j] += sleeve[:,None]*c["fur"]
        rgb[i] += ((abs(v["lintel"])>.54)*v["near"]*fall)[:,None]*c["fur"]
    if full>.05:
        swing = v["move"]*.79
        p = v["who"]
        flip = (act==2) | ((act==3)&(p%2==1)) | ((act==1)&(p>1)&(n//8%2==1))
        phase = swing*v["pace"]+p*1.82
        reach = .58+.21*np.sin(phase)+.11*low
        if act==1:
            reach = .5+.31*np.cos(swing*1.64+p*np.pi)
        if act==3:
            reach = .51+.24*np.cos(swing+np.pi*(p//2))+.1*e.thump
        since = age-v["delay"]
        reach = np.where(since<1.3,.15+.68*np.clip(since,0,1)**2,reach)
        active = (since>=0)&((age<=12)|(p<4+(n//8%3)*4))
        count = len(v["index"]) if age<=12 else sum(len(j) for j,u in v["edges"][:4+n//8%3*4])
        idx,group,u = v["index"][:count],v["group"][:count],v["along"][:count]
        d = np.where(flip[group],1-u,u)-reach.astype(np.float32)[group]
        body = bar(d+.10,.12+.055*low)
        rings = (d<-.24)&(d>-.62)&(np.cos(d*42+2*phase.astype(np.float32)[group])>.14)
        back = (active*full*np.where(p<4,1.,.52)).astype(np.float32)[group]
        nose = bar(d-.057,.032)
        for ch in range(3):
            rgb[idx,ch] += back*(body*(.74+.27*e.thump)*c["fur"][ch]+rings*c["tail"][ch]+nose*c["eyes"][ch])
    rgb *= s.light*(.2+.8*min(1.,max(0.,s.togo/8)))*(1-.18*stare)
    # A new note reveals two slitted eyes. Once through the ceiling
    # they trade between the lintel and the two front posts.
    i = v["beam"]
    show = (.54+.68*stare)*s.hero_light
    if full<.54 or age<.5 or f.pad["peek"].pressed or (act==1 and n%4<2):
        eyes(rgb,i,v["ledge"]-at,c,f.knob["whiskers"],show)
    else:
        post = 0 if age<1.5 else (n//2+act)%2
        idx,u = v["edges"][post]
        nose = reach[post]+.085+.14*v["offset"]
        aim = float(np.clip(1-nose if flip[post] else nose, .23, .77))
        eyes(rgb,idx,2*(u-aim),c,1.23*f.knob["whiskers"],show*1.15)
    rgb *= min(1.,.24+3*f.energy)
