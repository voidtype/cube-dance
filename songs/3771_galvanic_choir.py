"""Age of Enlightenment. A lemon glass globe sings on the front of a monastery.
Two galleries of little copper robes lean in to touch it. Each clear tone strikes
a new charge into the glass and a violet wire creeps towards the last hand.
At contact the entire order jumps together, white at the knuckles. The second
experiment sends the gallery upside down, the third splits every jumper in two."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Age of Enlightenment", "artist": "ShockOne", "bpm": 130.0, "seconds": 302}
SWATCHES = {"habit":"#ce5712", "cord":"#7014ff", "glass":"#fff212", "arc":"#fffbd4"}
KNOBS = {"leap": Knob(1,.35,1.4), "globe": Knob(1,.6,1.5)}
PADS = {"shock": Pad("fire","arc"), "invert": Pad("toggle","cord")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T
    rail = np.flatnonzero(cube.rails)
    post = np.flatnonzero(cube.posts)
    corners = np.flatnonzero(cube.corners)
    u = np.where(abs(x)<abs(z),x,z)[rail]
    glass = []
    for sign in (-1,1):
        i = np.flatnonzero((z>.58) & (sign*x>.58))
        glass.append((i,y[i], (x[i]-.91*sign)**2+(z[i]-.91)**2))
    return dict(h=Hero("lead",350,1120), s=Score(), rail=rail, post=post, corners=corners,
                glass=glass, u=u, y=y, z=z, x=x, diag=cube.diagonals, grain=cube.rng.random(cube.n).astype('f'),
                beat=0, side=0, pitch=.55, height=.52, note=9., hop=9., clap=9., tick=0.,
                test=0, low=0., man=9.)


def paint(rgb,i,c,w):
    a = np.flatnonzero(w>.008)
    rgb[i[a]] += w[a,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",350,1120),hop=9.,clap=9.,note=9.,man=9.,low=0.,tick=0.,beat=0,side=0,test=0)
    h = v['h']
    s = v['s'].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v['tick'] += b
    t = v['tick']
    if s.drop:
        v.update(beat=e.beats,test=s.drops)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v['test'] = max(s.drops,sum(p.kind=='chorus' and (not j or ph[j-1].kind!='chorus')
                                        for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.15))
    n = e.beats-v['beat']
    reverse = (n//8)%2
    act = (n//32)%3
    test = v['test']
    impact = max(0.,min(1.,(11-s.since)/3))
    go = max(s.drive,impact)
    v['hop'] = 0. if e.kick or s.drop else v['hop']+b
    v['clap'] = 0. if e.snap else v['clap']+b
    v['man'] = 0. if f.pad['shock'].pressed else v['man']+b
    v['low'] += (e.rumble-v['low'])*(1-np.exp(-b/.15))
    low = v['low']
    jump = min(v['man'],v['hop'],s.since)
    if s.since<1.1:
        jump = s.since*.75
    a = min(1.,jump/.84)
    lift = 4*a*(1-a)*f.knob['leap']
    current = max(go, float(v['man']<1.))
    v['note'] += b
    if h.note or (h.on and abs(h.pitch-v['pitch'])>.19 and v['note']>.3):
        v.update(note=0.,pitch=h.pitch,side=1-v['side'])
    v['height'] += (1.29*v['pitch']-.645-v['height'])*(1-np.exp(-b/.22))
    note = max(h.level,np.exp(-v['note']/.48))
    build = np.clip(1-s.togo/16,0,1)
    # The friars occupy different chords of the truss when standing and airborne.
    i,u = v['rail'],v['u']
    top = v['y'][i]>0
    near = v['z'][i]>.66
    high = v['y'][i] > np.where(top,.88,-.88)
    line = u*(4 if act!=1 else 3)+.5
    pair = np.floor(line).astype(int)%2
    together = (s.since<8 or v['man']<1 or n//16%2==0)
    stride = lift*current*(1 if together else np.where(pair==reverse,1.,.2))
    shift = (.07+.21*low)*np.sin(t*1.52+pair*3.14)*(1-build)
    d = np.abs(line-.5-np.floor(line)+shift*(1-stride))
    row = high == ((stride>.42) ^ (top & bool((test==2) ^ f.pad["invert"].active)))
    robe = (d<.18+.055*low+.045*impact) & (row | (stride>.94))
    reach = np.where(near,1.,.24+.64*go)
    rank = np.where(top & (s.opened<12) & (test==0),.16,1.)
    paint(rgb,i,c['habit'],robe*reach*rank*(.54+.34*current+.26*impact))
    # Bass swells between fists. The clap strikes the iron on the other row.
    wire = (d>.42-.065*low) & ~row
    paint(rgb,i,c['cord'],wire*reach*rank*(.13+.53*low+.31*build+.32*impact))
    fists = (np.abs(d-.30)<.047+.025*impact) & row
    paint(rgb,i,c['arc'],fists*reach*(.06+.55*current*max(e.crack,1-a)+.22*impact))
    i = v['corners']
    select = ((v['x'][i]*v['y'][i]>0)==bool(reverse)) | (impact>.1)
    power = (.18+.54*low+.28*impact)*np.where(v['z'][i]>0,1.,go*.62)
    paint(rgb,i,c['cord'],v['diag'][i]*power*(select | (e.crack>.42)))
    paint(rgb,i,c['habit'],(~v['diag'][i])*select*power*(.3+lift*current))
    # The front pair jump a yard clear of the wire. At the second shock
    # they leap from above, and at the third the two ranks pass each other.
    i = v['post']
    y = v['y'][i]
    depth = np.where(v['z'][i]>0,1.,.68*go)
    flip = bool(test==2 or (act==2 and reverse)) ^ f.pad['invert'].active
    foot = -y if flip else y
    jump_y = -.71+(.47+.51*s.storm+.16*impact)*lift*current
    dist = abs(foot-jump_y)
    if test>=3 or (n//16%2 and s.storm>.6):
        dist = np.minimum(dist,abs(foot+jump_y))
    paint(rgb,i,c['habit'],(dist<.16+.085*low)*depth*(.48+.53*current+.24*impact))
    paint(rgb,i,c['arc'],(dist<.03+.017*impact)*depth*(.06+current*(.24+.33*lift)))
    rip = abs(foot-(.8-2.4*v['clap']))
    paint(rgb,i,c['cord'],(rip<.155+.105*low)*depth*(.4+.65*go))
    # A trembling open circuit, shrinking to a single dark gap before contact.
    at = v['height']
    gap = abs(y-at)
    hand = (gap>.19+.44*(1-build)+.035*np.sin(42*t)) & (gap<.85)
    paint(rgb,i,c['cord'],hand*depth*(v['grain'][i]<.29+low*.42)*(.14+.6*build+.35*go))
    # Give the glass an unlit surround. The choir at the back only
    # answers in one transept at a time, then both on contact.
    front = v["z"]>.74
    answer = ((v["x"]>0)==bool(reverse)) & (v["y"]*(1-2*(n//16%2))>0)
    layer = np.where(front,1.,np.where(answer | ((impact>.1) & (v["z"]>-.55)),.66,.04))
    rgb *= layer[:,None]*s.light*(1-.81*build)*(1-.28*note)
    # One glass shell, with a second image in the far hand when the circuit closes.
    for j,(i,y,r2) in enumerate(v['glass']):
        main = j==v['side']
        if not main and go<.2 and not impact:
            continue
        r = np.sqrt(r2+(y-(at if main or test==2 else -at))**2)
        size = (.245+.14*note+.06*impact)*f.knob['globe']
        light = (1 if main else .28*go+.52*impact)*s.hero_light
        if main:
            rgb[i[r<size+.09]] *= .09
        paint(rgb,i,c['glass'],(abs(r-size)<.089)*light*(.62+.51*note))
        paint(rgb,i,c['arc'],(r<size*.55)*light*(.25+.81*note))
        rim = (abs(r-size-.52*v['note'])<.087) & (v['grain'][i]<.65)
        paint(rgb,i,c['glass'],rim*light*max(0.,1-v['note']))
    rgb *= min(1.,.21+3.4*f.energy)
