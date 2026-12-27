"""The Bay. A lemon rope from the bow, a single white skier carving lazy
S turns along three edges of turquoise water. The voice tugs her further
out, the bass piles water up against the posts and a snare throws it over
her shoulder. In the break she coasts past the reflection of the sunset.
At the chorus she cuts the wake, throwing a fan of foam up to the roof
against the coral sun. Coming back she takes a hand off the rope to wave."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Bay", "artist": "Metronomy", "bpm": 121.23, "seconds": 290}
SWATCHES = {"bay": "#008dcc", "crest": "#00eacb", "skier": "#f5ffff",
            "rope": "#ffec29", "sun": "#ff4936"}
KNOBS = {"lean": Knob(1., .58, 1.24), "spray": Knob(1., .3, 1.48)}
PADS = {"cut": Pad("fire","skier"), "wave": Pad("hold","rope")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # A continuous shoreline measured from front centre, with the turns
    # around the front two corner pieces included in its length.
    scale = np.maximum(np.abs(x),np.abs(z))
    shore = np.where(np.abs(z)>=np.abs(x),np.where(z>0,x/scale,4-x/scale),
                     np.sign(x)*(2-z/scale))
    i = np.flatnonzero((cube.rails | cube.corners) & (y<0) & (z>-.99))
    j = np.flatnonzero(cube.posts)
    a = np.flatnonzero((cube.rails | cube.corners) & (y>0) & (z>-.98))
    grain = cube.rng.random(cube.n).astype(np.float32)
    return dict(hero=Hero("voice",295,890), score=Score(),
                floor=i, d=shore[i], rim=(np.abs(y[i])>1.15) & (scale[i]>1.15),
                water=grain[i], front=z[i]>.95, bottom=cube.corners[i],
                post=j, high=(y[j]+1)*.5, side=np.sign(x[j]), near=z[j]>0,
                rod=(np.abs(x[j])>1.15).astype(np.float32)+2*(np.abs(z[j])>1.15),
                mist=grain[j], roof=a, sky=shore[a], line=y[a]>1.15,
                t=0., phase=0., kick=9., slap=9., note=9., cut=99.,
                start=0, bow=-1, launch=1., low=0., tug=0., glide=0., pitch=.45)


def add(rgb,idx,tone,level):
    lit = np.flatnonzero(level>.008)
    rgb[idx[lit]] += tone*level[lit,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",295,890),t=0.,phase=0.,kick=9.,slap=9.,note=9.,
                 cut=99.,start=0,bow=-1,low=0.,tug=0.,glide=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v["start"] = e.beats
    n = e.beats-v["start"]
    act = s.scene%4
    v["t"] += b
    t = v["t"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["note"] += b
    v["cut"] += b
    if h.note:
        v.update(tug=1.,note=0.,pitch=h.pitch)
    v["tug"] *= np.exp(-b/.34)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low,k,sn = v["low"],v["kick"],v["slap"]
    # After the big cut, smaller changes of edge on backbeats. Keep the
    # switches legible even through the extended final chorus.
    again = e.snap and s.storm>.66 and s.drops and v["cut"]>14 and n%8<3
    if s.drop or f.pad["cut"].pressed or again:
        v.update(cut=0.,launch=1. if s.drop or not again else .59,
                 phase=np.pi if v["bow"]<0 else 0.)
        v["bow"] *= -1
    cut = v["cut"]
    fan = max(0.,min(1.,(10-cut)*.5))*v["launch"]
    go = max(fan,s.drive)
    v["glide"] += ((.12+.20*go+.14*low+.55*v["tug"])-v["glide"])*(1-np.exp(-b/.19))
    pace = (1.36 if cut<1.2 else v["glide"]*(1.23 if act==2 else 1.))
    if not f.freeze:
        v["phase"] += b*pace*(-1 if f.reverse else 1)
    phi = v["phase"]
    way = np.sign(np.cos(phi))*(-1 if f.reverse else 1)
    radius = min(2.86,(1.19+.24*act+.36*go+.39*low+.33*fan)*f.knob["lean"])
    ski = radius*np.sin(phi)
    bow = v["bow"]
    turn = abs(np.sin(phi))**5
    # Bow wave. The kick sends two breaking crests away from the boat.
    # Dark troughs cut holes right through the water.
    i,d = v["floor"],v["d"]
    off = d-ski
    wake = -off*way
    spread = np.abs(d-bow)
    tide = np.sin(5.4*d-1.42*t+.8*np.sin(2*d+.71*t))
    trough = (tide>.01+.28*(1-go)) & ~v["bottom"]
    body = (.25+.28*low+.17*go)*trough*(v["front"] | (np.abs(d)<2.04))
    crest = np.clip((.36+.16*low-np.abs(spread-3.95*k))*6,0,1)*max(0.,1-k*.94)
    foam = np.clip(1-wake/(.64+.53*go),0,1)*(wake>.13)
    lace = .38+.62*(v["water"]>.35+.24*np.sin(16*wake))
    add(rgb,i,c["bay"],body*(1-.82*foam))
    add(rgb,i,c["crest"],crest*(.48+.53*go)+foam*lace*.9+(tide>.8)*.24)
    add(rgb,i,c["skier"],foam**2*lace*(.32+.22*turn))
    # One unbroken thin line, solid yellow where it is attached.
    rope = ((d-ski)*(d-bow)<=0) & v["rim"]
    hull = (spread<.21) & ~v["rim"]
    add(rgb,i,c["rope"],rope*(.71+.25*h.level)+hull*(.42+.45*e.thump))

    # A curling lip on each piling. One rail rises ahead of the others
    # and the front two have their own ripples, like the edges of a fan.
    j,y,side = v["post"],v["high"],v["side"]
    near,rod = v["near"],v["rod"]
    same = side==np.sign(ski)
    height = .065+.14*low+.08*np.sin(.83*t+side)+.14*same*turn+.08*go
    height += .04*np.sin(rod*2.7+3*t)+.17*e.thump
    surface = np.clip(1-(height-y)*1.9,.16,1)*(y<height)
    visible = np.where(near,1.,.09*go+.20*fan).astype(np.float32)
    add(rgb,j,c["bay"],surface*visible*(.54+.35*low))
    add(rgb,j,c["crest"],(np.abs(y-height)<.047+.026*low)*visible*.86)
    # The backbeat rolls a separate breaker up the outside of the turn.
    lip = .13+.84*(1-(1-min(1.,sn))**2)-.09*rod
    slap = np.clip((.19-np.abs(y-lip))*15,0,1)*max(0.,1-sn)
    add(rgb,j,c["crest"],slap*visible*(.41+.61*go)*(same | (n//8%2==1)))
    if fan:
        # First the vertical cut, then falling droplets in four arcs.
        sweep = cut%2
        u = np.clip(sweep-.08*rod-.13*(~near)-.16*(side!=bow),0,1.8)
        peak = .22+(.94-.06*rod)*np.clip(1-(u-.77)**2/.63,0,1)
        behind = peak-y
        spray = np.clip(1-behind/(.59*f.knob["spray"]),0,1)*(behind>=0)
        fleck = .31+.69*(v["mist"]>.29+.26*np.sin(34*y+7*t))
        add(rgb,j,c["skier"],spray*fleck*fan*1.12)
        add(rgb,j,c["crest"],(np.abs(behind)<.075)*fan*.77)

    # Coral evening sun across a folded shoreline. A low reflection
    # moves the other way through the blue, broken by the waves.
    horizon = 1.16*np.cos(t*np.pi/(16 if act==3 else 32)) if not fan else .86*bow
    a,sky = v["roof"],v["sky"]
    disk = np.abs(sky-horizon)
    size = .29+.12*h.level+.10*go+.62*fan
    sun = np.clip((size-disk)*12,0,1)
    add(rgb,a,c["sun"],sun*(.61+.24*go+.26*fan))
    add(rgb,a,c["rope"],(disk<size*.42)*v["line"]*(.39+.44*e.air))
    glint = (np.abs(d-horizon)<size*.75) & (tide<-.34) & ~v["rim"]
    add(rgb,i,c["sun"],glint*.52)
    # A wave to the town, up and back at every syllable.
    hand = max(f.pad["wave"].held,min(1.,max(0.,cut-1)*fan))
    lift = .69+.16*np.sin(t*4)+.11*v["pitch"]
    flag = (np.abs(y-lift)<.071) & near & same
    add(rgb,j,c["rope"],flag*hand*(.6+.63*v["tug"]))
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*(.82+.27*fan)

    # The skier always has clear water either side of her.
    head = np.abs(off)
    width = .145+.083*v["tug"]+.055*fan
    rgb[i[head<width+.097]] *= .08
    add(rgb,i,c["skier"],np.clip((width-head)*38,0,1)*(1.02+.35*h.level)*s.hero_light)
    # When she rounds a buoy the sung note throws a white cap on
    # the corresponding front post, visible from the shore.
    round_buoy = np.clip((abs(ski)-.73)*5,0,1)
    distance = np.abs(y-np.minimum(.89,height+.09+.22*v["pitch"]))
    cap = distance<.070+.046*v["tug"]
    rgb[j[near & same & (distance<.163)]] *= 1-.87*round_buoy
    add(rgb,j,c["skier"],cap*near*same*max(v["tug"],.59*h.level,round_buoy)*s.hero_light)
    rgb *= min(1.,.14+4*f.energy)
