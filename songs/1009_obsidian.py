"""Perfect Dark. Black glass turns edge-on, seen by its red bevels.
Each tone chips a bright scallop into the front. The kick strikes a
fault from underneath, the clap splits the crown, and the bass pries
the cut open. At the drop the whole pane fractures from a corner.
The second strike splits it from opposite corners at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Perfect Dark", "artist": "Funkin Matt", "bpm": 132.0, "seconds": 151}
SWATCHES = {"glass": "#980008", "cut": "#ff0802", "lip": "#ff4126", "edge": "#ffccbb"}
KNOBS = {"tilt": Knob(0., -1.4, 1.4), "cleave": Knob(1., .5, 1.55)}
PADS = {"strike": Pad("fire", "edge"), "twin": Pad("toggle", "cut")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Radius on the curved fracture, measured from four impact points.
    r = np.array([np.sqrt((x-a)**2+(y-b)**2+.65*(z-1)**2)
                  for a,b in ((-.93,-.93),(.93,.93),(.93,-.93),(-.93,.93))])
    front = np.flatnonzero(z>.69)
    return dict(score=Score(), lead=Hero("lead", 324, 938), x=x,y=y,z=z, radius=r,
                floor=np.flatnonzero((y<-.74)&(z>-.5)), cap=np.flatnonzero((y>.74)&(z>-.65)),
                flank=np.flatnonzero(cube.posts), front=front, sweep=np.where(abs(x)<.78,x,z),
                angle=.42, torque=0., k=9., clap=9., note=9., burst=99.,
                point=0, pitch=.4, start=0, sign=1, low=0., slot=-1, tooth=0, pair=False)


def mark(rgb, i, hit, colour):
    rgb[i[hit]] += colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",324,938), k=9., clap=9., note=9., burst=99.,
                 start=0, low=0., pair=False, slot=-1, torque=0.)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["sign"] *= -1
    v["note"] += b
    if s.drop:
        v.update(start=e.beats, pair=s.drops%2==0, angle=.72, torque=0., tooth=0)
        if f.track and getattr(f.track,"phrases",None):
            v["pair"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases)
                            if p.time <= (f.track.elapsed or 0)+.15) >= 2
    v["burst"] = 0. if s.drop or f.pad["strike"].pressed else v["burst"]+b
    burst = v["burst"]
    wide = min(1.,max(0.,(9-burst)*.65))
    pair = v["pair"] ^ f.pad["twin"].active
    n = e.beats-v["start"]
    flip, fold, act = n//8%2, n//16%2, s.scene%3
    go = max(wide,s.drive)
    full = s.storm>.62 or s.drops and go>.72
    # In the exposed intro and break the rear and the inner strips
    # disappear, leaving the knife edges silhouetted against the stage.
    reveal = min(1., .32+s.opened/48) if not full else 1.
    x,y,z = v["x"],v["y"],v["z"]
    # The offbeat bass torques the glass by a notch. Only advance when
    # there is low end between the kick and the next downbeat.
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["k"]%1
    slot = int(phase*4)
    low = min(1.,max(e.rumble, f.audio.bass))
    v["low"] += (low-v["low"])*(1-np.exp(-b/.11))
    if slot != v["slot"]:
        v["slot"] = slot
        if slot and low>.23:
            v["torque"] += (.046+.14*low)*go*(1-2*flip)
            v["tooth"] += 1
    push = v["torque"]*(1-np.exp(-b/.11))
    v["torque"] -= push
    v["angle"] += push + b*(.085+.14*go)*(1-2*flip)
    a = v["angle"]+f.knob["tilt"]
    # Two bevels with a band of complete darkness between. The break
    # closes them to a single glint. A second pane hinges out at 32.
    w = .19+.17*v["low"]+.13*wide
    tilt = .24*np.sin(a*.7)
    for j in range(1+int((act==1 or pair) and go>.55 and full)):
        turn = a if not j else 1.57-a*.76
        d = x*np.cos(turn)+y*np.sin(turn)+tilt*(z-.6)
        if fold:
            d += .33*abs(y)-.1
        gap = abs(d) - w*f.knob["cleave"]
        width = (.055+.071*go+.03*wide)*(.68 if j else 1)
        face = (abs(gap)<width)&(z>(-.63 if full else .24))
        rgb[np.flatnonzero(face)] += c["glass"]*(.6+.62*go)*reveal
        rim = (abs(gap+width*.68)<.031+.012*go)&(z>.1)
        rgb[np.flatnonzero(rim)] += c["cut"]*(.55+.36*go)*reveal

    # Staggered facets on the posts slip into new positions on low notes.
    i = v["flank"]
    row = y[i]*(1.18+.53*fold)+np.sign(x[i])*(.17*v["tooth"]+.11*flip)
    facets = abs(row-np.rint(row))<.039+.069*v["low"]
    mark(rgb,i,facets & ((z[i]>0)|bool(fold and full)),c["cut"]*go*(.28+.71*v["low"]))
    k,cl = v["k"],v["clap"]
    if k<.78:
        i = v["floor"]
        run = abs(x[i])+.68*(1-z[i])
        if flip:
            run = abs(1-run)
        tip = .1+2.06*k
        mark(rgb,i,(abs(run-tip)<.235)&(z[i]>(-.5 if full else .55)),c["cut"]*(1-.58*k)*(.47+.66*go))
        mark(rgb,i,abs(run-tip)<.062,c["lip"]*go)
    i = v["cap"]
    q = v["sweep"][i]
    if cl<.85:
        split = abs(q) if not fold else .5+.5*q*v["sign"]
        mark(rgb,i,(abs(split-1.52*cl)<.166)&(z[i]>(-.65 if full else .42)),c["lip"]*(1-cl)*(.5+.65*go))
    air = min(1.,3*e.air)*max(0.,1-abs(phase-.52)*5)
    teeth = abs(4*q+.5*flip-np.rint(4*q+.5*flip))<.125
    mark(rgb,i,teeth & (z[i]>.28),c["edge"]*.68*air)
    # Flakes spin off in a series of widening shell fractures. The second
    # strike cuts back in from outside, crossing the first on the pillars.
    if burst<9:
        for j in range(1+int(pair)):
            r = v["radius"][j]
            front = .27+2.9*(1-np.exp(-1.12*(burst%2)))
            d = (front-r+4.26)%1.42
            edge = (d<(.25 if pair else .33))&(z>-.1)
            rgb[np.flatnonzero(edge)] += c["cut"]*(.91-.21*j)*wide
            rgb[np.flatnonzero(edge & (d<.083))] += c["edge"]*.86*wide
    dim = min(1., .12+.88*max(0.,s.togo)/8)
    rgb *= s.light*dim*(1-.21*h.shine)
    # An articulated note moves the chip even if two pitches are joined.
    if h.note or (h.on and v["note"]>.24 and abs(h.pitch-v["pitch"])>.14):
        point = int(h.pitch>.47)*2 + (v["point"]+1)%2
        v.update(point=point, pitch=h.pitch, note=0.)
    i = v["front"]
    r = v["radius"][v["point"],i]
    travel = min(1.,v["note"]/.82)
    cut = .23+.64*v["pitch"]+1.08*(1-(1-travel)**2)
    if act==2:
        cut = 2.2-cut
    glow = max(h.level, np.exp(-v["note"]/.57))
    line = abs(r-cut)
    mark(rgb,i,line<.21,c["cut"]*(.31+.61*glow)*s.hero_light*dim)
    mark(rgb,i,line<.089,c["edge"]*glow*1.21*s.hero_light*dim)
    if not full:
        rgb[z<.22] *= .16
        rgb *= .55+.27*reveal
    rgb *= min(1., f.energy*4.)
