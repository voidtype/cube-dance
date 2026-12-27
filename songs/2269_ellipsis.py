"""Three peach dots waiting for the rest of the sentence. On each attack
the first vaults over the others on the outer rods. The kick stamps a blue
underline and the clap returns the carriage. In the break the three hesitate,
breathing in turn. At the drop each jump leaves a solid dash behind the next
three dots. On the reprise a second sentence types towards the first."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "...Don't Stop", "artist": "Daniel Bortz", "bpm": 124.0, "seconds": 373}
SWATCHES = {"peach": "#ff995d", "paper": "#fff1cb", "carbon": "#0743ff", "ink": "#0087c2"}
KNOBS = {"spacing": Knob(1.,.78,1.36), "weight": Knob(1.,.58,1.35)}
PADS = {"jump": Pad("fire","peach"), "backspace": Pad("hold","carbon")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    depth = cube.rails & (abs(x)>abs(z))
    i = np.flatnonzero((z>0)&~depth)
    a,b = x[i],y[i]
    side = np.maximum(abs(a),abs(b))
    a,b = a/side,b/side
    # Four letter spaces to an edge, starting in the top left.
    u = np.where(abs(a)>abs(b),np.where(a>0,6-2*b,14+2*b),
                 np.where(b>0,2+2*a,10-2*a))
    j = np.flatnonzero(depth)
    r = np.flatnonzero((z<0)&~depth)
    return dict(hero=Hero("lead",355,1010), score=Score(),
                face=(i,u,(side>.94)|cube.diagonals[i]),
                depth=(j,z[j],y[j]>0,x[j]>0),
                back=(r,np.minimum(abs(x[r]),abs(y[r])),x[r]*y[r]>0,cube.corners[r]),
                anchor=.5, age=9., beat=9., clap=9., bass=0., start=0,
                tap=0, pitch=.5, ticks=0., way=1, answer=False, bar=8.5)


def gap(x):
    return x-16*np.rint(x/16)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",355,1010),anchor=.5,age=9.,beat=9.,clap=9.,bass=0.,
                 start=0,tap=0,pitch=.5,ticks=0.,way=1,answer=False,bar=8.5)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,anchor=.5,age=9.,tap=0,way=1,answer=s.drops%2==0)
        if f.track and f.track.phrase:
            v["answer"] = sum(p.kind=="chorus" and (not m or f.track.phrases[m-1].kind!="chorus")
                              for m,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span)>1
    n = e.beats-v["start"]
    v["ticks"] += b
    v["age"] += b
    k = v["beat"] = 0. if e.kick or s.drop else v["beat"]+b
    clap = v["clap"] = 0. if e.snap else v["clap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.21))
    low = v["bass"]
    slam = max(0.,min(1.,(12-s.since)/4))
    go = max(s.drive,slam)
    rapid = s.storm>.6 or slam>.1
    act = s.scene%3
    echo = v["answer"] and rapid
    step = f.knob["spacing"]
    # A line break turns the writing around with the three dots in place.
    way = -1 if (bool(n//16%2) ^ f.pad["backspace"].held) else 1
    if v["way"]!=way:
        v["anchor"] = (v["anchor"]-way*2*step)%16
        v["way"] = way
    note = h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["age"]>.26)
    if (note or s.drop or f.pad["jump"].pressed or
            (e.beat and v["age"]>(.35 if rapid else 1.6) and go>.4)):
        v["anchor"] = (v["anchor"]+way*step)%16
        v.update(age=0.,tap=(v["tap"]+1)%3,pitch=h.pitch)
    age = v["age"]
    jump = min(1.,age/(.19 if rapid else .34))
    landing = np.exp(-age/.38)
    i,u,outer = v["face"]
    x = gap((u-v["anchor"])*way)
    # Two dots stay absolutely still. The third jumps on the outer
    # rods and lands on all four. A pitched hit changes the arc length.
    pos = step*(-1+3*jump)
    d = abs(x-pos)
    body = np.minimum(abs(x),abs(x-step))
    weight = f.knob["weight"]
    quiet = .5+.5*np.cos(v["ticks"]*2.1-x*2.1)
    size = (.23+.038*go+.035*quiet)*weight
    keys = np.clip((size-body)*16+.5,0,1)
    hopping = np.clip(((.28+.13*landing+.05*v["pitch"])*weight-d)*14,0,1)
    hopping *= outer | (jump>.86) | (jump<.12)
    # Kick sets down a block of type opposite the dots, bass draws out
    # the underline from that block. Cut it down to one rod in a rest.
    if s.drop:
        v["bar"] = 9.5
    if e.kick and not s.drop:
        v["bar"] = (v["anchor"]+8)%16
    ix = gap(u-v["bar"])
    shift = min(1.,k*2.3)
    stamp = np.clip((1.7-abs(ix+1.45-2.9*shift))*6,0,1)*max(0.,1-1.25*k)
    line = (abs(ix-1)<.9+1.48*low)*((~outer) | (low>.61))
    light = s.light*(.11+.89*min(1.,max(0.,s.togo/8)))
    page = c["carbon"]*(line*(.37+.45*low)*go)[:,None]
    page += c["ink"]*(stamp*(.19+.64*go))[:,None]
    # During a verse the carriage returns in three blue steps. During
    # the drop it sticks, the hops joining into a single peach stroke.
    end = 1.1+1.4*np.exp(-clap/.43)
    tab = abs(gap(ix*way+8+end+1.0))
    if rapid:
        trail = np.clip((x+3.8+1.25*slam)*7,0,1)*np.clip((-x-.48)*8,0,1)
        page += c["peach"]*(trail*(.65+.35*slam))[:,None]
        page += c["paper"]*((abs(x+1+3.9*min(1.,2*age))<.22)*landing)[:,None]
    else:
        tail = (abs(tab-np.rint(tab))<.32)*(tab<1.4)*go
        page += c["ink"]*(tail*(.32+.43*e.crack))[:,None]
    if echo or (act==2 and go>.4 and n//8%2):
        reply = gap(u+v["anchor"]-8)*way
        marks = (abs(reply-np.rint(reply)*step)<.33)&(abs(reply)<1.46)
        page += c["peach"]*(marks*(.42+.48*slam))[:,None]
    # Let the ink set over a fraction of a beat, independently of
    # the crisp leading dot. Clear the old page on cue jumps.
    if f.discontinuity or "ink" not in v or s.drop:
        v["ink"] = page.copy()
    v["ink"] += (page-v["ink"])*(1-np.exp(-b/.135))
    page = v["ink"]*light
    page[page<.074] = 0
    hit = keys*(.47+.24*go+.22*quiet)
    dots = np.maximum(hit,hopping*(.74+.36*landing))
    page *= (1-np.maximum(keys,hopping))[:,None]
    page += c["peach"]*(dots*s.hero_light)[:,None]
    page += c["paper"]*(hopping*(.22+.71*landing+.23*h.level)*s.hero_light)[:,None]
    rgb[i] = page
    # The clap throws the return lever down the two upper rails. The
    # lower pair hold the three bass impressions, opening on the offbeat.
    i,z,top,right = v["depth"]
    z = z*np.where(right,1.,-1.) if n//8%2 else z
    lever = np.clip((.39-abs(z+.86-2.95*clap))*16,0,1)*top
    beat = getattr(f.audio,"beat",0.)
    hat = min(1.,2.4*e.air)*max(0.,1-abs(beat-.5)*5)
    dent = abs(z-.51*np.rint(z/.51))
    ink = (dent<.063+.065*low)*(~top)*((right==bool(n//4%2)) | (act==1) | rapid)
    rgb[i] = (c["carbon"]*(ink*(.42+.58*low))[:,None]+c["peach"]*.72*lever[:,None]+
              c["paper"]*((dent<.052)*hat*top)[:,None])*light*go
    i,edge,half,corner = v["back"]
    carbon = (abs(edge-.55*low)<.15+.08*slam)&~corner
    carbon &= (half==bool(n//2%2)) | (slam>.1)
    rgb[i] = c["carbon"]*(carbon*(.33+.38*low)*go*light)[:,None]
    rgb *= min(1.,.18+f.energy*3)
