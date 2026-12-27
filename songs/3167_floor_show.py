"""Vegas. Pink stockings, an ice-blue stiletto on each kick and a fan
of ostrich plumes across the proscenium. Each lead attack lifts a feather
clear of the line, snare ruffles the rest. The bass spreads the footlights
beneath the dancers. At the drop they go heels over head, landing in the
splits. The next line cartwheels in canon, then dances on the ceiling."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Vegas", "artist": "TC", "bpm": 174.0, "seconds": 214}
SWATCHES = {"silk": "#ff0277", "heel": "#00bbff", "plume": "#9021ff", "gem": "#c3faff"}
KNOBS = {"height": Knob(1., .5, 1.25), "feathers": Knob(1., .5, 1.65)}
PADS = {"splits": Pad("fire", "silk"), "ceiling": Pad("toggle", "heel")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype('f').T
    # Treat the front rail and both wings as one continuous stage.
    stage = np.where(abs(z)>abs(x),x,np.sign(x)*(1.84-z))
    legs = np.flatnonzero(cube.posts)
    bars = [np.flatnonzero((~cube.posts)&(sign*y>0)&(z>-.77)) for sign in (-1,1)]
    return dict(hero=Hero("lead",387,838),score=Score(),x=x,y=y,z=z,bars=bars,
                legs=legs,stage=stage,outer=(abs(x)+abs(y)+abs(z)),
                lace=cube.diagonals,grain=cube.rng.random(cube.n).astype('f'),
                k=9.,slap=9.,cue=9.,pitch=.4,foot=1,pluck=0,step=0,act=0,
                plume=np.zeros(7,'f'),t=0.,low=0.,spread=99.,first=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",387,838),k=9.,slap=9.,cue=9.,foot=1,
                 step=0,act=0,low=0.,spread=99.,first=0,t=0.)
        v["plume"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(first=e.beats,act=s.drops,k=0.,step=0)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["act"] = sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                           for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.08) or s.drops
    n = e.beats-v["first"]
    v["t"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["cue"] += b
    v["k"] += b
    if e.kick:
        v["k"] = 0.
        v["step"] += 1
        v["foot"] = (1,-1,-1,1)[v["step"]%4] if n//8%2 else -v["foot"]
    v["plume"] *= np.exp(-b/.71)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.165 and v["cue"]>.26):
        spot = min(6,int(h.pitch*7))
        if spot==v["pluck"]:
            spot = (spot+3)%7
        v.update(pluck=spot,cue=0.,pitch=h.pitch)
        v["plume"][spot] = 1.
    v["plume"][v["pluck"]] = max(v["plume"][v["pluck"]],.68*h.level)
    v["spread"] = 0. if f.pad["splits"].pressed else v["spread"]+b
    age, act = s.since,v["act"]
    encore = max(0.,min(1.,(12-age)/3))
    go = max(s.drive,encore)
    low,t,k = v["low"],v["t"],v["k"]
    split = max(max(0.,1-v["spread"]/2),encore*np.clip((age-2.7)*2,0,1)*np.clip(7-age,0,1))
    upside = (age<3.2 or (act>=2 and n//8%2==0 and age>=7) or (act>0 and s.scene%3==2)) ^ f.pad["ceiling"].active
    pull = np.clip(s.togo/8,0,1)
    light = (.28+.72*pull)*s.light*(1+.55*encore)
    x,y,z = v["x"],v["y"],v["z"]
    # One leg planted while the other kicks. A slight delay to the
    # second pair produces a line of dancers kicking in sequence.
    i = v["legs"]
    front = z[i]>0
    u = (.5+(-1 if upside else 1)*.6*y[i])
    swing = x[i]*v["foot"]>0
    canon = ((act==2) or n//16%2==1)
    delay = .19*(~front)+(.24 if canon else 0.)*(~swing)
    kick = np.clip((k-delay)/1.22,0,1)
    arc = 4*kick*(1-kick)
    amp = np.where(swing | canon | (encore>.1),1.,.15)
    rest = .14+.09*np.sin(2.8*t+2*x[i])+.11*low
    heel = rest+.65*amp*arc*f.knob["height"]*(.34+.66*go)
    if age<3.2:
        if act>=3:
            heel = .5+.39*np.cos(np.pi*(age/1.6-.18*(~front)))*np.sign(x[i])
        else:
            heel = .12+.77*np.sin(np.pi*(age/3.2-delay))**2
    heel = np.clip(heel,.08,.92)
    gap = u-heel
    # Cut the stocking off with a garter and a black gap above the shoe.
    knee = .29+.26*low+.12*encore
    leg = (gap>.084)&(gap<knee)
    garter = abs(gap-knee)<.034
    weight = np.where(front,1.,.51*((encore>.1) | (s.scene%2==1))) * (.42+.58*go)
    power = weight*light*(1-.68*split)
    body = leg*(.56+.44*amp)*power
    shoe = (abs(gap)<.066+.037*e.thump)*power
    rgb[i] += (body[:,None]*c["silk"]+shoe[:,None]*c["heel"]*1.32+
               ((garter*.72+(abs(gap)<.022)*arc)*power)[:,None]*c["gem"])
    # Moving pool of footlights. When they land in the splits the
    # pink legs shoot out from centre and the heels hit the wings.
    i = v["bars"][int(upside)]
    a = abs(v["stage"][i])
    centre = .18+.56*low+.12*np.sin(t*1.5)
    beam = abs(a-centre)<.13+.07*go
    bulbs = np.cos(25*a+3*e.thump)>0
    feet = (beam*(.55+.6*low)+bulbs*(a<.86)*.36*(e.air>.15))*(1-split)
    if act>=3 and age<8:
        feet = (abs(a-1.35*abs(np.cos(age*1.96)))<.24)*(1-split)
    boot = abs(a-.98)<.16
    rgb[i] += light*((feet*(.4+.6*go)+split*((a<.82)&(a>.09)))[:,None]*c["silk"]+
                     (boot*(.82*e.thump*go+split))[:,None]*c["heel"])
    # The headdress. Seven plumes on the front, extending into
    # the wings on claps. Each stem bends out from its own root.
    i = v["bars"][1-int(upside)]
    a = v["stage"][i]
    snap = v["slap"]
    bend = .07*np.sin(2*t)+.13*np.sin(np.pi*min(1.,snap))*v["foot"]
    q = (a+bend*abs(a))*(3.4-.57*low)+3.5
    feather = np.floor(q).astype(int)
    centre = q-feather-.5
    fringe = abs(centre+.093*np.sin(11*a+t*3)+.07*(v["outer"][i]-2))
    near = (feather>=0)&(feather<=6)
    sing = v["plume"][np.clip(feather,0,6)]*near
    width = (.16+.09*low+.065*encore)*f.knob["feathers"]
    vane = fringe<width
    stage = np.where(near,1.,.52*encore)
    glow = (.36+.64*go)*stage*light*(1-.93*sing)
    quill = (fringe<.08)*(.64+.36*e.air)
    ripple = np.clip(1-abs(abs(a)-2.45*snap)*2.6,0,1)
    rgb[i] += ((glow*vane)[:,None]*c["plume"]+
               (glow*(quill+ripple))[:,None]*c["silk"])
    jewel = (fringe<.26)*sing+(v["lace"][i] & (v["grain"][i]>.55))*encore*.47
    rgb[i] += s.hero_light*(.58+.42*pull)*(
        (sing*(fringe<.46))[:,None]*c["heel"]*1.36+jewel[:,None]*c["gem"])
    rgb *= min(1.,.15+3*f.energy)
