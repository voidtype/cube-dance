"""Zorba's log cableway. A bouzouki pluck advances a green log by one
ratchet stop past the ivory trestles. The cut ends are lemon yellow. As the
picking accelerates, logs pile onto the opposite cable and pick up speed.
Stamps bounce the supports and claps knock off chips. On the final rush the
trestles fold in sequence, dropping their loads into a cobalt sea. Two dancers
take turns kicking up spray amongst the wreckage."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Horos Tou Zorba (I) / Zorba's Dance", "artist":"Mikis Theodorakis", "bpm":165.44, "seconds":251}
SWATCHES = {"lime":"#7cc415","bark":"#965017","wood":"#ffc12a","chalk":"#fff4cb","sea":"#0051ff","foam":"#82efff"}
KNOBS = {"Slope":Knob(1,.35,1.85), "Timber":Knob(1,.55,1.48)}
PADS = {"Shove":Pad("fire","wood"), "Capsize":Pad("fire","sea")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Both cables come over the ridge, across the front, down a post
    # and along the beach. Give the lacing at each bend some travel too.
    tracks = []
    for sign in (1,-1):
        X = x*sign
        top = (y>0)&cube.rails
        across = abs(x)<abs(z)
        line = np.full(cube.n,-5.,np.float32)
        for mask,pos in ((top & ~across & (X<0),.5+.43*z),
                         (top & across & (z>0),1.5+.43*X),
                         (cube.posts & (z>0) & (X>0),2.5-.43*y),
                         (cube.rails & (y<0) & across & (z>0),3.5-.43*X)):
            line[mask] = pos[mask]
        for k in range(3):
            bend = cube.corners & (z>0) & ((X>0)==(k!=0)) & ((y>0)==(k!=2))
            line[bend] = k+1+.098*(g.grain[bend]-.5)
        i = np.flatnonzero(line>=0)
        tracks.append((i,line[i]))
    groups = []
    for mask in (cube.posts,cube.rails & (y>0),cube.rails & (y<0),cube.corners):
        i = np.flatnonzero(mask)
        groups.append((i,x[i],y[i],z[i],g.grain[i]))
    return dict(score=Score(),hero=Hero("lead",350,860),tracks=tracks,groups=groups,
                outer=(abs(x)+abs(z)>1.9),rope=(y>1.) & (z>.86), t=0.,ratchet=0.,travel=0.,
                note=9.,stamp=9.,clap=9.,side=1,plucks=0,pace=0.,pitch=.5,fall=999.,manual=999.,
                bass=0.,begin=0,previous=0.)


def mark(rgb,i,tone,a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",350,860),ratchet=0.,travel=0.,note=9.,stamp=9.,clap=9.,
                 plucks=0,pace=0.,fall=999.,manual=999.,begin=0,previous=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for k in ("t","stamp","clap","note","fall","manual"):
        v[k] += b
    if s.drop:
        v.update(fall=0.,begin=e.beats,stamp=0.,clap=0.)
    if f.pad["Capsize"].pressed:
        v["manual"] = 0.
    fall = min(v["fall"],v["manual"] if v["manual"]<16 else 999.)
    crash = fall<998
    smash = max(0.,min(1.,(12-fall)/3))
    n = e.beats-v["begin"]
    step = n//8%2
    busy = max(s.drive,smash)
    alive = min(1.,.22+f.energy*3.6)
    if e.kick:
        v["stamp"] = 0.
    if e.snap:
        v["clap"],v["side"] = 0.,-v["side"]
    # Listen for separate attacks inside a run of connected notes.
    pluck = h.note or (h.on and v["note"]>.22 and
                      (abs(h.pitch-v["pitch"])>.145 or h.level-v["previous"]>.16))
    v["previous"] = h.level
    v["pace"] *= np.exp(-b/5)
    if pluck or f.pad["Shove"].pressed:
        v.update(note=0.,pitch=h.pitch,plucks=v["plucks"]+1)
        v["pace"] = min(1.,v["pace"]+.14)
        v["ratchet"] += (.11+.13*h.pitch+.13*v["pace"])*f.knob["Slope"]
        if f.pad["Shove"].pressed:
            v["ratchet"] += .9
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    bass = v["bass"]
    energy = min(1.,.16+v["pace"]*.6+.36*busy)
    v["ratchet"] += b*(.018+energy**3*.19+.25*crash)*f.knob["Slope"]
    v["travel"] += (v["ratchet"]-v["travel"])*(1-np.exp(-b/.094))
    way = v["travel"]
    plink = max(np.exp(-v["note"]/.34),h.level*.56)
    kick,clap = v["stamp"],v["clap"]
    # The trestles. One ribbon on each post, two moving collars and a
    # large solid foot. Knock them flat in order from the back left.
    i,x,y,z,_ = v["groups"][0]
    front = z>0
    order = 2.*front+(x>0)
    collapse = np.clip((fall-order*1.52)*.88,0,1) if crash else np.zeros_like(x)
    top = .95-1.98*collapse**2
    above = (y<top)
    power = np.where(front,1.,.085*busy)
    shaft = above*v["outer"][i]*(.21+.06*busy)
    pair = .42*np.sin(way*1.9+order*1.57)
    cuff = abs(abs(y-pair)-(.14+.24*bass))<.082+.05*bass
    mark(rgb,i,c["chalk"],shaft*power)
    mark(rgb,i,c["bark"],cuff*above*power*(.41+.26*bass))
    foot = -.79+1.35*max(0.,1-abs(kick-.34)*2.3)
    mark(rgb,i,c["wood"],(abs(y-foot)<.11+.13*bass)*above*power*(.33+.36*busy))
    if crash:
        mark(rgb,i,c["chalk"],(abs(y-top)<.26)*smash)
        # Zorba and his partner trade steps, then kick together.
        dancer = np.where((x>0)==bool(v["plucks"]%2),1.,.43 if step else .16)
        leg = -.77+(.66+.85*v["pitch"])*dancer*max(plink, .66*e.thump)
        wave = .17*np.sin(way*2.8+order)
        mark(rgb,i,c["sea"],(y<leg+wave)*collapse*power)
        mark(rgb,i,c["foam"],(abs(y-leg-wave)<.14)*collapse*power)
    # Claps release chalk chips from a pair of overhead brackets.
    i,x,y,z,grain = v["groups"][1]
    a = np.where(abs(x)<abs(z),x,z)
    bracket = abs(a-.54*v["side"])<.095+.14*bass
    chip = abs(abs(a-.54*v["side"])-1.85*clap)<.18
    mark(rgb,i,c["chalk"],v["rope"][i]*(.24+.12*bass)*(not crash))
    mark(rgb,i,c["lime"],bracket*(.21+.28*busy)*np.where(z>0,1.,.12))
    mark(rgb,i,c["chalk"],chip*(.28+.36*busy)*(grain>.42)*(z>0))
    # Dust becomes surf. Each thump pushes two breakers into the beach.
    i,x,y,z,grain = v["groups"][2]
    a = np.where(abs(x)<abs(z),x,z)
    reach = np.where(z>0,1.,.085*busy)
    d = abs(a)-.82+min(1.,kick*1.6)
    shore = np.sin(a*8+way*2.15*np.sign(z)+x*3)
    mark(rgb,i,c["sea"] if crash else c["bark"],(shore>.81-.22*bass-.68*crash)*reach*(.19+.32*busy+.52*crash))
    mark(rgb,i,c["foam"] if crash else c["wood"],(abs(d)<.21)*reach*max(0.,1-kick)*(.45+.65*busy))
    i,x,y,z,grain = v["groups"][3]
    flank = (x*v["side"]>0)^(y<0)
    shower = (grain<.12+.34*e.crack+.14*smash)*((z>0)| (smash>.4))
    mark(rgb,i,c["chalk"],shower*(flank|crash)*(.14+.28*busy+.16*smash))
    if crash:
        mark(rgb,i,c["sea"],(y<0)*(z>0)*(grain>.22)*(.7+.3*smash))
    rgb *= s.light*(.22+.78*min(1.,s.togo/8))*(1-.18*plink)
    # A cut end, two black binding grooves and a second cut end.
    # Even in the first test there is a load on the front span.
    for j,(i,u) in enumerate(v["tracks"]):
        if j and not (smash or (not crash and n>=16 and n//16%3!=2)):
            continue
        spacing = 1.89 if crash else (2.37 if step or j else 2.68)
        phase = way*(.71 if j else 1.)+1.44+1.04*j
        d = (phase-u)/spacing
        d = (d-np.floor(d))*spacing/f.knob["Timber"]
        length = .60+.14*energy+.15*smash
        trunk = (d<length)&(abs(d-.19)>.033)&(abs(d-length+.18)>.034)
        ends = trunk & ((d<.114)|(d>length-.108))
        # Shadows travel with the timber. Once the posts are down
        # the broken lengths drift on the surface instead.
        gain = (.63+.22*plink+.12*smash)*(.74 if j else 1.)
        if crash:
            gain *= np.where(u>2.95,.09,1.)
        gain *= np.where(f.cube.corners[i],.33,1.)
        shadow = i[(d<length+.032) & (u<2.95 if crash else True)]
        rgb[shadow] *= .16
        glow = s.hero_light*(.45+.55*min(1.,s.togo/6))
        mark(rgb,i,c["lime"] if not j else c["bark"],(trunk & ~ends)*gain*glow)
        mark(rgb,i,c["wood"],ends*gain*glow)
        mark(rgb,i,c["chalk"],ends*plink*glow*.55)
    rgb *= alive
