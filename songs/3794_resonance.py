"""Space Ballad. Three moons in 4:2:1 resonance, sulphur, cracked ivory
and dusty mauve. The voice pulls little tides out of the front of the
dark planet. The moons leave whole, ringing orbits at the drop. On later
passes the rings buckle away from the crowd and change their inclination."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Space Ballad - Totally Enormous Extinct Dinosaurs 'sings' Remix", "artist": "TEED, Fur Coat, Argenis Brito", "bpm": 123.0, "seconds": 361}
SWATCHES = {"sulphur": "#ffde09", "ivory": "#fff3cd", "dust": "#be61da", "umbra": "#692497"}
KNOBS = {"orbit": Knob(1., .3, 2.), "tides": Knob(1., .45, 1.6)}
PADS = {"resonate": Pad("fire","sulphur"), "eclipse": Pad("hold","dust")}


def path(cube, route, lane):
    # Measure equal arcs along the truss. Each corner owns the bend
    # between the incoming and outgoing straight parts of the orbit.
    ids, turns, line = [], [], []
    for n,a in enumerate(route):
        b, prev = route[(n+1)%len(route)], route[n-1]
        i,u = cube.route(a,b)
        edge = cube.edges[i]
        k = cube.corner[a]
        p = cube.xyz01[k]
        ahead = (4,2,1).index(a^b)
        behind = (4,2,1).index(a^prev)
        bend = abs(p[:,ahead]-(a>b))-abs(p[:,behind]-(a>prev))
        ids.extend([k,i[edge]])
        turns.extend([n+bend,n+u[edge]])
        other = np.delete(np.abs(cube.xyz[i[edge]]),ahead,axis=1)
        strip = (other[:,0]<1.14).astype(int)+2*(other[:,1]<1.14)
        line.extend([cube.diagonals[k] if lane==0 else (~cube.diagonals[k]) &
                     (np.abs(cube.xyz[k,2])>(1.18 if lane==1 else .98)), strip==lane])
    i = np.concatenate(ids)
    q = (np.concatenate(turns)/len(route)).astype(np.float32)
    # Two lookup rows per orbit, plain and wired, sampled at finer
    # resolution than one LED. The three paths share their radial grid.
    sample = (np.rint(q*1024).astype(np.int32)%1024)+1024*np.concatenate(line)
    return i, sample, np.where(cube.xyz[i,2]>.85,1.,.49).astype(np.float32)


def setup(cube):
    front = (3,7,5,1)
    loops = [(front,0), ((3,7,6,4,5,1),1), ((3,2,6,7,5,1),2),
             ((3,7,5,4,0,1),1), ((3,7,5,1,0,2),2)]
    x,y,z = (cube.xyz/1.3).T
    lip = np.flatnonzero((z>.74)&(y<-.74))
    crown = np.flatnonzero((z>.74)&(y>.74))
    return dict(hero=Hero("voice",285,610), score=Score(), rings=[path(cube,*r) for r in loops],
                lip=lip, crown=crown, grid=np.tile(np.arange(1024,dtype=np.float32)/1024,2),
                wire=np.arange(2048)>=1024, x=x, theta=0., start=0, event=99., note=9.,
                kick=9., crack=9., pitch=.5, mouth=.25, voice=0., order=0, flip=1,
                low=0., paint=np.zeros((3,cube.n),np.float32))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,610), theta=0., start=0, event=99., note=9.,
                 kick=9., crack=9., voice=0., order=0, low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["event"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    if e.snap:
        v["flip"] *= -1
    if s.drop or f.pad["resonate"].pressed:
        v.update(event=0., start=e.beats, theta=0., order=v["order"]+1)
        if s.drop and f.track and f.track.phrase:
            v["order"] = sum(p.kind=="chorus" and (not n or f.track.phrases[n-1].kind!="chorus")
                             for n,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n, age = e.beats-v["start"],v["event"]
    flare = np.clip((10-age)/2,0,1)
    drive = max(s.drive,flare)
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    # A full resonance takes eight bars. In a break they drift at a
    # quarter of that speed. Conjunctions pull the entire system forward.
    v["theta"] += b*f.knob["orbit"]*(.25+.75*drive)/32
    t = v["theta"]
    orbital = t+.006*np.sin(4*np.pi*t)
    phases = (4*orbital, 2*orbital+.5, orbital+.125)
    shadow = (.75+.20*np.sin(2*np.pi*t)) if f.pad["eclipse"].held else .19+.08*low
    # Each phrase tips one of the two inclined orbits through the glass.
    act = (n//16+max(0,v["order"]-1))%4
    story = (0, 3 if act in (1,2) else 1, 4 if act>=2 else 2)
    if h.note or h.on and v["note"]>.24 and abs(h.pitch-v["pitch"])>.18:
        v["voice"] += 1
        hand = 1 if v["voice"]%2 else -1
        v.update(note=0., pitch=h.pitch, mouth=(.25 if hand==1 else .75)+.20*(h.pitch-.5))
    page = v["paint"]
    page.fill(0.)
    opening = .22+.78*min(1.,s.togo/8)
    u,wire = v["grid"],v["wire"]
    for j,(idx,tone) in enumerate(zip(story,("sulphur","ivory","dust"))):
        i,sample,depth = v["rings"][idx]
        gap = phases[j]-u
        gap -= np.rint(gap)
        r = (.026,.031,.048)[j]*(.8+.42*drive+.54*low)
        distance = abs(gap)
        if j==1:
            distance = abs(distance-.022-.053*e.crack)*1.34
        body = np.clip((r-distance)*96,0,1)
        if j==1:
            body *= abs(gap)>.009+.031*e.crack
        wake = np.clip(1-gap/(r+.022+.044*drive),0,1)*(gap>0)
        sun = np.clip((r*.6-distance)*125,0,1)
        # Four, two and one wavefronts released in each two-bar phrase.
        beat = (age if age<32 else 32*t)
        wave = (beat/(2<<j)-j*.175)%1
        ring = np.clip(1-abs(abs(gap)-wave*.5)/.036,0,1)
        full = max(flare,s.storm*.38 if s.drops and s.storm>.62 else 0.)
        arc = wire*(.30+.20*drive+.43*full)*(abs(gap)<.048+.041*drive+.37*full)
        if n//8%2 and not flare:
            arc *= np.sin(37.7*u+6.28*phases[j])>-.27
        dark = abs((u-t-.5)-np.rint(u-t-.5))
        cover = np.clip((dark-.28*shadow)*48,0,1)
        power = np.maximum(body,.66*wake)
        power = np.maximum(power,arc)
        power = np.maximum(power,ring*full*(.69+.26*low))
        shine = (power*cover*opening*(.78+.29*flare))[sample]*depth
        lit = np.flatnonzero(shine>.01)
        extra = sun[sample[lit]]*(.09+.16*e.thump)
        dest = i[lit]
        ink = shine[lit]*(.74 if j==1 else 1.12 if j==2 else 1.)
        for chan in range(3):
            page[chan,dest] += (c[tone][chan]+c["ivory"][chan]*extra)*ink
    # The sub drags a thick violet shadow over the front of the floor.
    # On the kick two sulphur crescents shoot out of either side of it.
    k = v["lip"]
    gap = abs(v["x"][k]-.26*np.cos(2*np.pi*t))
    page[:,k] += c["umbra"][:,None]*((gap<.09+.42*low)*(.4+.42*drive)*opening)
    rim = abs(gap-.12-min(.95,1.4*v["kick"]))<.145
    page[:,k] += c["sulphur"][:,None]*(rim*max(0.,1-v["kick"])*drive*opening)
    # A clap cleaves the upper edge. The hats expose just the chips.
    k = v["crown"]
    x = v["x"][k]*v["flip"]
    fissure = abs(abs(x+.17)-.15-.88*v["crack"])
    page[:,k] += c["ivory"][:,None]*((fissure<.11)*max(0.,1-v["crack"])*drive*opening)
    hat = min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.5)*5)
    page[:,k] += c["dust"][:,None]*((np.sin(24*x)>.36)*hat*drive*opening)
    page *= s.light
    # Every vocal attack pulls a bright tidal arc from the dark side,
    # swelling outwards at the pitch and holding through a long vowel.
    i,sample,depth = v["rings"][0]
    d = abs(u-v["mouth"])
    d = np.minimum(d,1-d)
    wave = max(.82*h.level,np.exp(-v["note"]/.51))
    tide = abs(d-.063*min(v["note"],1.65))
    shape = np.clip((.031*f.knob["tides"]-tide)*100,0,1)
    shape = shape[sample]
    lit = np.flatnonzero(shape)
    page[:,i[lit]] += c["ivory"][:,None]*(shape[lit]*wave*s.hero_light)
    rgb[:] = page.T*min(1.,.15+f.energy*3.)
