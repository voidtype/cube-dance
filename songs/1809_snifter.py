"""Spenny Henny. Burnt amber swings round a balloon glass, leaving slow
legs on the glass. A punched gold price tag at the lip flicks to each
syllable. The kick knocks the foot, the snare catches the cut crystal.
The glass turns clean over on the first drop. On the next it rolls the
other way, then the liquor divides in two and climbs both walls at once.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Spenny Henny", "artist": "Mitekiss;Verbz", "bpm": 174.0, "seconds": 224}
SWATCHES = {"oak": "#ab2400", "brandy": "#ff5702", "lip": "#ffc53e",
            "gold": "#ffdf12", "crystal": "#defff1", "glass": "#0a9a83"}
KNOBS = {"swirl": Knob(1.,.25,1.8), "pour": Knob(1.,.5,1.46)}
PADS = {"tip": Pad("fire","brandy"), "double": Pad("hold","gold")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # The price tag swings on the front U, with a hole near one end.
    front = (z>.71)&((cube.rails & (abs(x)<abs(z)) & (y>0))|cube.posts|(cube.corners & (y>0)))
    i = np.flatnonzero(front)
    u = np.where(abs(x)>abs(y),np.sign(x)*(2-y/np.maximum(abs(x),.01)),x/np.maximum(y,.01))
    j = np.flatnonzero(cube.posts)
    lane = (abs(x[j])>.94).astype(np.float32)+2*(abs(z[j])>.94)
    bottom = np.flatnonzero(cube.rails & (y<0))
    top = np.flatnonzero(cube.rails & (y>0))
    rim = np.where(abs(x)<abs(z),x,z)
    return dict(score=Score(),hero=Hero("voice",310,810),x=x,y=y,z=z,top=top,bottom=bottom,
                tag=i,u=u[i],posts=j,lane=lane,rim=rim,corner=np.flatnonzero(cube.corners & (z>0)),
                edge=cube.diagonals,near=(z>.71),wet=np.zeros(len(j),np.float32),
                low=0.,turn=0.,angle=0.,time=0.,knock=9.,clink=9.,age=99.,round=0,
                note=9.,price=.68,side=1,catch=0.,start=0,glint=1,spin=0.)


def add(rgb,col,a,i=None):
    lit = np.flatnonzero(a>.005)
    rgb[lit if i is None else i[lit]] += col*a[lit,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,810),knock=9.,clink=9.,age=99.,round=0,
                 note=9.,low=0.,start=0,spin=0.,angle=0.)
        v["wet"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["note"] += b
    if s.drop or f.pad["tip"].pressed:
        v.update(age=0.,round=v["round"]+1,start=e.beats,spin=0.)
        if s.drop and f.track and f.track.phrase:
            v["round"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    else:
        v["age"] += b
    age,t = v["age"],v["time"]
    n = e.beats-v["start"]
    reverse = -1 if v["round"]==2 else 1
    surge = max(0.,min(1.,(10-age)/2))
    go = max(s.drive,surge)
    rolling = age<10 or (s.storm>.55 and s.calm<5 and v["round"]>0)
    pair = f.pad["double"].held or (rolling and (v["round"]>=3 or s.scene%3==2))
    v["knock"] = 0. if e.kick or s.drop else v["knock"]+b
    v["clink"] = 0. if e.snap else v["clink"]+b
    if e.snap:
        v["glint"] *= -1
    k,snap = v["knock"],v["clink"]
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.31))
    low = v["low"]
    if h.note:
        v["side"] *= -1
        v.update(note=0.,price=.38+1.6*h.pitch)
    flash = max(np.exp(-v["note"]/.46),h.level)
    # A heavy slosh with a delayed return. Wind it up to the right lip
    # before the first tumble, left on the next.
    v["turn"] += b*(.21+.19*go+.39*low)*f.knob["swirl"]
    wind = min(1.,max(0.,1-s.togo/16))
    if rolling:
        v["spin"] += reverse*b*(np.pi/(3 if age<8 else 4+n//16%2*2))*(.76+.44*low)*f.knob["swirl"]
        angle = v["spin"]+reverse*.73
        lean = .23*np.sin(v["spin"]*.5)
    else:
        rock = (.43+.57*low)*np.sin(v["turn"])
        angle = (1-wind)*rock-wind*reverse*.73
        lean = .14*np.cos(v["turn"])
    # Follow the short way round when setting it back on the table.
    error = (angle-v["angle"]+np.pi)%(2*np.pi)-np.pi
    v["angle"] += error*(1-np.exp(-b/(.13 if rolling else .55)))
    x,y,z = v["x"],v["y"],v["z"]
    sn,cs = np.sin(v["angle"]),np.cos(v["angle"])
    side = x*sn+y*cs
    if pair:
        side = np.minimum(side,y*cs-x*sn)
    shear = y*sn-x*cs
    # Only the slice touching the bowl is coloured. A narrow, bright
    # meniscus separates the thick centre from the dark stem and air.
    d = side+.66+lean*(z-.7)+.11*shear*shear-.2*low-.11*e.thump
    depth = (.345+.245*low+.12*surge)*f.knob["pour"]
    liquor = np.clip((depth+d)*15,0,1)*np.clip((.035-d)*24,0,1)
    shine = np.clip((.089-abs(d))*19,0,1)
    power = (.49+.40*go+.21*surge)*np.clip(.47+.66*z,.05,1)
    add(rgb,c["oak"],liquor*power)
    add(rgb,c["brandy"],liquor*np.clip(1+d/depth,0,1)*power)
    add(rgb,c["lip"],shine*power*.87)
    # Legs remember the last part of the glass that was wet. Let them
    # drain at different rates on the three longitudinal strips.
    i,lane = v["posts"],v["lane"]
    v["wet"] *= np.exp(-b/(.86+.51*lane))
    np.maximum(v["wet"],liquor[i],out=v["wet"])
    crawl = np.sin(8*y[i]+t*(1.4+.39*lane)+3.2*lane)
    legs = np.clip((crawl+.21)*2.6,0,1)*v["wet"]*(1-liquor[i])
    add(rgb,c["brandy"],legs*(.47+.39*low)*v["near"][i],i)
    # Foot and rim are cut from green glass. The foot rings outwards
    # under the kick. Snare reflections jump to the opposite facets.
    i = v["bottom"]
    foot = abs(abs(v["rim"][i])-1.52*k)
    add(rgb,c["glass"],(foot<.255)*go*max(0.,1-k)*(.27+.73*v["near"][i]),i)
    add(rgb,c["crystal"],(foot<.075)*go*max(0.,1-k*1.35),i)
    i = v["corner"]
    facet = (x[i]*y[i]*v["glint"]>0)
    add(rgb,c["glass"],facet*(.29+.48*go)*(~v["edge"][i]),i)
    add(rgb,c["crystal"],facet*v["edge"][i]*max(0.,1-snap*1.38)*(.4+.56*go),i)
    i = v["top"]
    q = v["rim"][i]
    rim = abs(q-.62*np.sin(v["turn"]*.77))
    add(rgb,c["glass"],(rim<.37)*(.53+.37*e.air)*v["near"][i],i)
    cut = abs(abs(q)-min(.97,snap*1.25))
    add(rgb,c["crystal"],(cut<.108)*go*max(0.,1-snap)*(.4+.6*v["near"][i]),i)
    if surge:
        # A second thin reflection travels against the spirit in the
        # curved bowl for the first two bars.
        back = abs(shear-.74*np.sin(v["spin"]*1.5)+.12*z)
        add(rgb,c["brandy"],(back<.237)*surge*np.clip(.5+.57*z,.13,1))
        add(rgb,c["lip"],(back<.065)*surge*.7)
    rgb *= s.light*max(.14,min(1.,s.togo/8))
    # Each syllable flicks the punched ticket across the front of the glass.
    i = v["tag"]
    tip = v["side"]*v["price"]
    if rolling:
        tip += .56*np.sin(v["spin"])
    v["catch"] += (tip-v["catch"])*(1-np.exp(-b/.122))
    gap = v["u"]-v["catch"]
    width = .15+.17*abs(np.cos(4.3*min(1.1,v["note"])))+.08*flash
    hole = abs(gap+.51*width)
    tag = (abs(gap)<width) & (hole>.056)
    rgb[i[abs(gap)<width+.105]] *= .055
    bright = s.hero_light*(.74+.36*flash)
    add(rgb,c["gold"],tag*bright,i)
    add(rgb,c["crystal"],(abs(gap-.81*width)<.048)*bright*flash,i)
    rgb *= min(1.,.21+3.4*f.energy)
