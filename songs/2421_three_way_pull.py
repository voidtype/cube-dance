"""Three people pulling on one ribbon. Coral, jade and sky mark three
vertices around the front. Two hold fast and the third is drawn into a
thin thread. Every synth note changes who pulls and leaves a mark in the silk.
At the chorus all three spring into balance and trade places. The second
chorus inverts the triangle. In the last the ribbon slips, pools in folds
along the sill and snaps back into shape.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Bizarre Love Triangle - 2024 Digital Master", "artist": "New Order", "bpm": 118.36, "seconds": 261}
SWATCHES = {"coral": "#ff3653", "jade": "#00e694", "sky": "#589cff", "pearl": "#fff4f6"}
KNOBS = {"stretch": Knob(1.,.45,1.48), "twist": Knob(1.,0.,1.55)}
PADS = {"change": Pad("fire","coral"), "let go": Pad("hold","sky")}
HUES = ("coral","jade","sky")


BINS = 512


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Angle measured from the floor. Equal angles, even through the corners.
    face = np.flatnonzero((z>.735)&(cube.posts | cube.corners | (abs(x)<.77)))
    depth = np.flatnonzero(cube.rails & (abs(z)<.77))
    other = np.flatnonzero((z<-.74)&~cube.corners)
    angle = np.arctan2(x,-y)*(1.5/np.pi)
    return dict(hero=Hero("lead",440,1420),score=Score(), face=face,depth=depth,other=other,
                angle=np.tile(np.arange(BINS,dtype=np.float32)*3/BINS,2),
                far=np.arange(BINS,dtype=np.float32)*3/BINS, z=z[depth],
                front_id=(np.rint(angle[face]*BINS/3).astype(int)%BINS
                          +BINS*((z[face]>.91)&~cube.diagonals[face])),
                back_id=np.rint(angle[other]*BINS/3).astype(int)%BINS,
                quadrant=((x[depth]>0)+2*(y[depth]>0)).astype(int),
                thread=np.arange(2*BINS)>=BINS, gathering=False, caught=np.zeros(3),
                t=0., home=0, who=0, odd=2, note=8., pitch=.4, kick=8., snare=8.,
                turn=0., target=0., hands=np.zeros(3), drop=0, release=0., low=0.,
                mark=np.zeros(3), roll=0.)


def wrap(d):
    return d-3*np.floor(d/3+.5)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(t=0.,home=0,turn=0.,target=0.,note=8.,kick=8.,snare=8.,drop=0,
                 release=0.,gathering=False,hero=Hero("lead",440,1420))
        v["hands"][:] = v["mark"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["note"] += b
    if s.drop:
        v.update(home=e.beats,drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time)
        v["target"] = round(v["turn"])+(.5 if v["drop"]==2 else 0.)
        v["hands"][:] = 1.
    n = e.beats-v["home"]
    t = v["t"]
    rush = np.clip((11-s.since)/3,0,1)
    chorus = max(rush,s.storm if s.drops else 0.)
    go = max(rush,s.drive)
    reverse = -1 if (n//8+v["drop"])%2 else 1
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snare"] = 0. if e.snap else v["snare"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.21))
    k,a,low = v["kick"],v["snare"],v["low"]
    # Recognise a change of pitch on a legato line as well as an attack.
    strike = h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.27)
    if strike or f.pad["change"].pressed:
        step = 1 if h.pitch>=v["pitch"] else -1
        v["who"] = (v["who"]+step)%3
        v.update(note=0.,pitch=h.pitch)
        v["hands"][v["who"]] = 1.
        v["mark"][v["who"]] = step
        if chorus>.57:
            v["odd"] = (v["who"]+1)%3
    if e.beat and not s.drop:
        if n%4==0:
            v["odd"] = (v["odd"]+reverse)%3
        if chorus>.58:
            if n%(2 if v["drop"]==1 else 1)==0:
                v["target"] += reverse*(.5 if n//16%2==0 else 1.)
        elif n%8==0:
            v["target"] += .5*(-1 if s.scene%2 else 1)
    v["hands"] *= np.exp(-b/.59)
    v["turn"] += (v["target"]-v["turn"])*(1-np.exp(-b/(.29 if chorus>.58 else .91)))
    v["roll"] += b*(.34+.44*go+.41*low)
    # The whole triangle yields to bass tension, then springs past centre.
    turn = v["turn"]+f.knob["twist"]*(.10*np.sin(v["roll"])+.19*reverse*(low-.5)
                                        +.18*np.sin(6.5*k)*np.exp(-k*1.7))
    slip = (v["drop"]>=3 and n%32>=26 and chorus>.48) or f.pad["let go"].held
    v["release"] += (float(slip)-v["release"])*(1-np.exp(-b/(.95 if slip else .31)))
    fall = v["release"]
    dim = s.light*(.22+.78*np.clip(s.togo/8,0,1))
    tension = f.knob["stretch"]*(1-chorus)
    pull = .115*tension*(.4+.6*low)
    i = v["face"]
    # Three vertex positions and their smooth pull toward the sill.
    ids = np.arange(3)
    loose = (ids==v["odd"])
    pos = turn+ids+np.array([0.,-pull,pull])[(ids-v["odd"])%3]
    pos = wrap(pos).astype(np.float32)
    if slip and not v["gathering"]:
        v["caught"] = pos.copy()
    v["gathering"] = bool(slip)
    if slip:
        pos = v["caught"]
    pos = pos*(1-fall)+np.array([-.26,0.,.26],np.float32)*fall
    # Punch the three note heads out of the ribbon after it has been coloured.
    bead = []
    front = np.zeros((2*BINS,3),np.float32)
    rear = np.zeros((BINS,3),np.float32)
    for j,name in enumerate(HUES):
        hue = c[name]
        hand = v["hands"][j]
        tail = tension*loose[j]
        d = wrap(v["angle"]-pos[j])
        r = abs(d)
        # The third ribbon loses all but the outward-facing silk. The
        # other two gather into bright, broad tapered folds with a black hem.
        width = (.102+.053*low+.046*chorus+.057*hand+.046*e.thump)*(1-.61*fall)
        silk = np.clip((width+.077*tail-r)*31,0,1)
        thread = v["thread"]
        weave = np.where((tail>.46) & ~thread,.03,1.)
        shade = (.51+.32*go+.18*rush)*(1-.38*tail)
        band = silk*weave*shade*(.94-.43*np.minimum(1.,r/width))
        hem = (abs(r-width-.058-.079*tail)<.016)*(1-.45*tail)
        front += hue*((band+hem*.73)*dim)[:,None]
        # The clap sends a pair of ripples out along all three strands.
        fold = np.clip(1-abs(r-.09-.41*a)/.065,0,1)*max(0.,1-a)*go
        front += c["pearl"]*(fold*dim*.58)[:,None]
        # The newest synth note leaves a pearl sliding toward its partner.
        gap = abs(d-v["mark"][j]*(1-hand)*.248)
        bead.append((r,gap,hand,hue,tail))
        # Three fainter reflections tug in counterphase behind the DJ.
        m = v["other"]
        echo = abs(wrap(v["far"]+pos[j]+.27*reverse))<(.032+.058*low+.038*rush)
        rear += hue*(echo*(.05+.25*go+.17*rush)*dim)[:,None]
    # Four end-on lengths of silk snap taut with the kick. The bass
    # holds the knots out in space. Hats pick out the loose selvage.
    m = v["depth"]
    path = .5-.64*v["z"]
    way = v["quadrant"]
    if n//16%2:
        path = np.where(way>=2,1-path,path)
    knot = abs(path-.14-.59*low)<.055
    snap = np.clip(1-abs(path-k*1.51)/.178,0,1)
    hat = (np.cos(path*27+v["roll"]*3)>.74)*e.air
    tones = np.stack([c[name] for name in HUES])[(way+v["odd"])%3]
    rgb[m] += tones*((knot*.46+snap*.68+hat*.33)*dim*go)[:,None]
    for j,(r,gap,hand,hue,tail) in enumerate(bead):
        size = .067+.032*hand+.042*rush-.022*tail
        core = r<size
        front[core] *= .18
        front += hue*(core*(.69+.35*hand+.2*chorus)*s.hero_light)[:,None]
        bright = (gap<.049)*hand
        front += c["pearl"]*((bright+.19*(r<.025))*s.hero_light)[:,None]
    rgb[i] = front[v["front_id"]]
    rgb[v["other"]] = rear[v["back_id"]]
    rgb *= min(.92,.23+3*f.energy)
