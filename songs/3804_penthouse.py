"""A red penthouse over a single green basement room. Each syllable lets
somebody else in, while rain runs down the stairwells and the kick shakes
the foundations. Two floods hit at the chorus, one from above and one
from below. Identical windows now, with a narrow dry floor between them.
The next storm tips the building and sends the two floods through each other."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "A Lot Like Me", "artist": "The Offspring", "bpm": 129.11, "seconds": 268}
SWATCHES = {"penthouse":"#fa2424", "cellar":"#00b786", "water":"#02ffd0",
            "foam":"#cdffed", "lamp":"#ffb398"}
KNOBS = {"rain":Knob(1,.2,2.3), "tilt":Knob(1,0,2.)}
PADS = {"deluge":Pad("fire","water"), "exchange":Pad("toggle","penthouse")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    post = np.flatnonzero(cube.posts)
    rails = np.flatnonzero(cube.rails)
    cross = np.flatnonzero(cube.corners)
    front = z[rails]>.81
    u = np.where(abs(x[rails])<abs(z[rails]), x[rails], z[rails])
    windows = np.clip((u*4.8+4).astype(int),0,7)
    return dict(hero=Hero("voice",430,1080), score=Score(), post=post, rails=rails, cross=cross,
                y=y[post], x=x[post], z=z[post], lane=cube.rng.uniform(0,1,len(cube.runs))[
                    np.repeat(np.arange(len(cube.runs)),[r.stop-r.start for r in cube.runs])].astype(np.float32)[post],
                diagonal=cube.diagonals[cross], high=y[cross]>0, near=z[cross]>0,
                upper=y[rails]>0, front=front, rear=z[rails]<-.81, u=u, room=windows,
                slot=abs(u*4.8+3.5-windows), t=0., fall=0., pulse=9., crack=9.,
                flood=99., lamp=0, old=7, age=9., lit=np.zeros(8,np.float32), swell=0., hand=1,
                storms=0, start=0)


def put(rgb,i,a,c):
    k = np.flatnonzero(a>.01)
    if len(k):
        j, w = i[k], a[k].astype(np.float32)
        for n in range(3):
            rgb[j,n] += c[n]*w


def render(f,rgb):
    v,c = f.state,f.colour
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if f.discontinuity:
        v.update(fall=0.,pulse=9.,crack=9.,flood=99.,age=9.,swell=0.,start=0,storms=0)
        v["lit"][:] = 0
    v["t"] += b
    t = v["t"]
    if s.drop or f.pad["deluge"].pressed:
        v.update(flood=0.,start=e.beats,storms=v["storms"]+1)
    else:
        v["flood"] += b
    if e.snap:
        v["hand"] *= -1
    v["pulse"] = 0. if e.kick else v["pulse"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    v["age"] += b
    v["lit"] *= np.exp(-b/3.6)
    if h.note:
        a = min(7,int(h.pitch*8))
        if a == v["lamp"]:
            a = (a+v["hand"])%8
        v.update(age=0.,old=v["lamp"],lamp=a)
        v["lit"][a] = 1.
    v["swell"] += (e.rumble-v["swell"])*(1-np.exp(-b/.18))
    bass = v["swell"]
    k, sn = v["pulse"],v["crack"]
    kick = max(0.,1-1.35*k)
    slap = max(0.,1-1.42*sn)
    n = e.beats-v["start"]
    act = n//32%3
    age = v["flood"]
    wave = np.clip((12-age)/3,0,1)
    flood = max(wave, s.storm**2 if v["storms"] else 0.)
    tilt = bool(v["storms"]%2==0 and v["storms"])
    go = max(s.drive, wave, .74*min(1,1.65*f.energy))
    life = min(1.,.27+f.energy*2.75)
    red,green = c["penthouse"],c["cellar"]
    if f.pad["exchange"].active:
        red,green = green,red
    # Along the posts a dry storey rocks between two water surfaces.
    # On the second flood each side is lifted over the opposite floor.
    i = v["post"]
    y,x,z = v["y"],v["x"],v["z"]
    front = z>0
    lean = f.knob["tilt"]*(.06+.32*tilt)*np.sin(.76*t)*flood
    gap = .72-.31*flood-.16*bass-.14*kick
    if age<2:
        gap = .66-.58*np.sin(np.pi*min(1.,age/1.55)*.5)
    elif tilt and flood>.5:
        gap -= .42*np.sin(np.pi*(age-2)/4)
    high = y-lean*x+.08*np.cos(t+x*2+z)
    d = abs(high)-abs(gap)
    back = np.where(front,1.,.43*((x*v["hand"])>0))
    under = (high>0) ^ bool(gap<0)
    # Long rents in the water, revealing the dark building behind it.
    depth = (.14+.20*flood+.11*bass)
    ripples = np.cos(23*d-2.3*t+v["lane"]*3)
    body = (d>0)&(d<depth)&(ripples>-.23)
    weight = body*back*(.24+.37*go+.38*flood)
    put(rgb,i,weight*under,red)
    put(rgb,i,weight*(~under),green)
    crest = np.clip((.036+.052*flood+.033*kick-abs(d))*45+.5,0,1)
    crest *= back*(.47+.69*flood+.23*kick)
    put(rgb,i,crest*under,red)
    put(rgb,i,crest*(~under),c["water"])
    put(rgb,i,(abs(d)<.042)*back*flood,c["foam"])

    # On alternate eight bars the snare sweeps a different stairwell.
    v["fall"] += b*(.28+.55*go+.47*slap)*f.knob["rain"]
    rain = y if act!=1 else y*np.sign(x)
    drop = rain*1.31+v["lane"]*3+v["fall"]
    tail = drop-np.floor(drop)
    streak = np.maximum(0,1-tail/(.13+.13*go))
    put(rgb,i,streak*back*(.28+.51*go+.19*e.air)*(d<0),c["water"])
    cut = y*v["hand"]-(.77-2.3*sn)
    put(rgb,i,(abs(cut)<.18)*slap*go*front,c["lamp"])

    # A row of expensive windows at the top. Their reflection gradually
    # gains rooms of its own. On impact the two patterns match exactly.
    i = v["rails"]
    u, room, slot = v["u"],v["room"],v["slot"]
    top = v["upper"]
    face = v["front"]
    pattern = (room+n//4)%4
    tenants = v["lit"][room]
    row = (pattern!=act) | (tenants>.28)
    windows = (slot<.224+.075*bass)&row
    copies = (flood>.48) | (tenants>.36) | (room==3)
    side = (~face)&(~v["rear"])
    places = face | (side & (pattern==1))
    bright = np.where(face,1.,.53)*(.44+.25*go+.29*flood)
    put(rgb,i,windows*places*top*bright,red)
    put(rgb,i,windows*places*(~top)*copies*bright,green)
    # The kick throws a split in the pavement, then it zips up again.
    radius = abs(u) if act!=2 else abs(u-.35*v["hand"])
    split = abs(radius-min(1.,k*1.54))<.17+.08*bass
    put(rgb,i,split*(~top)*kick*go*(~v["rear"]),c["water"])
    # The reflection breaches the roof, then recedes.
    spray = (abs(u+.68-1.28*(age%2))<.32) & (top ^ tilt)
    put(rgb,i,spray*wave*.78*face,c["water"])
    i = v["cross"]
    lit = v["near"] & (v["diagonal"] ^ (n//8%2==1)) & ((t>16) | v["high"])
    put(rgb,i,lit*v["high"]*(.34+.52*slap+.23*flood),red)
    put(rgb,i,lit*(~v["high"])*(.29+.65*kick+.27*flood),green)
    put(rgb,i,v["diagonal"]*v["near"]*flood*(.38+.36*bass),c["water"])
    dim = .23+.77*min(1.,s.togo/8)
    rgb *= s.light*dim*(1-.17*h.shine)

    # Voice. Each syllable opens a whole window, and leaves its old
    # room glowing in the opposite apartment for a beat.
    i = v["rails"]
    hold = max(h.level,np.exp(-v["age"]/.65))
    door = face & (slot<.44)
    bulb = (room==v["lamp"])*(.31+.87*hold)
    echo = (room==v["old"])*np.exp(-v["age"]/1.13)
    beam = door*np.where(top | (flood>.48),bulb,echo)*s.hero_light
    # A sustained word blows out the next window on either side.
    rgb[i[face & (abs(room-v["lamp"])==1)]] *= 1-.88*hold
    put(rgb,i,beam,c["foam"] if flood>.48 else c["lamp"])
    rgb *= life
