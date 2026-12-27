"""At dawn two prisoners walk the length of a steel bridge. Each low note
leaves another footprint behind an apricot lamp or an ice-blue one. The
drums shake loose sheets of river fog, leaving the white line in the middle.
At the exchange both lamps go white, pass, and run down the far banks.
The next crossing happens underneath, in the river's reflection."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"One Day", "artist":"Etherwood", "bpm":174.0, "seconds":291}
SWATCHES = {"fog":"#58b4a9","iron":"#176c79","east":"#ff7935",
            "west":"#269aff","frost":"#dbf9ff","line":"#fffafa"}
KNOBS = {"stride":Knob(1,.45,1.65), "mist":Knob(1,.2,1.5)}
PADS = {"exchange":Pad("fire","line"), "river":Pad("toggle","fog")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    bank = np.flatnonzero((abs(z)>.79) & ~((abs(z)<abs(x)) & (abs(z)<abs(y)) & cube.rails))
    # Each bank is a bent bridge. Zero at the border, +/-3 at the water.
    u,v = x[bank],y[bank]
    route = []
    for sign in (1,-1):
        height = v*sign
        route.append(np.where(abs(u)>abs(height),np.sign(u)*(2-height),
                              np.where(height>0,u,4*np.sign(u)-u)))
    water = np.flatnonzero(cube.rails & (y<0))
    roads = np.flatnonzero(cube.rails & (abs(z)<.79))
    face = np.flatnonzero(z[bank]>0)
    return dict(face=face,score=Score(), hero=Hero("lead",290,600), bank=bank, route=route,
                front=z[bank]>0, cross=cube.diagonals[bank], x=x, y=y, z=z,
                span=np.where(z[bank]>0,1.,.39).astype(np.float32),
                water=water, wave=(x[water]*3.1+z[water]*4.8),
                roads=roads, low=0.,time=0.,step=0.,feet=[],last=.78,
                kick=8.,snap=8.,meet=999.,count=0,start=0,wind=0.,pace=0.,
                quiet=0.,ready=False,run=0.,beat=0.,lastnote=8.,pitch=.3)


def band(x,w):
    return np.clip(.5+48*(w-abs(x)),0,1)


def paint(rgb,i,col,value):
    use = np.flatnonzero(value>.01)
    if len(use):
        rgb[i[use]] += value[use,None]*col


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",290,600),feet=[],kick=8.,snap=8.,meet=999.,
                 quiet=0.,ready=False,run=0.,low=0.,lastnote=8.,start=0,count=0,step=0.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["time"] += b
    t = a["time"]
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-b/.2))
    bass = a["low"]
    # The first heavy break is tagged as a verse. Arm on a hole in the
    # sub and catch its return even if the deck doesn't call a chorus.
    a["quiet"] = a["quiet"]+b if e.drive<.44 else 0.
    if a["quiet"]>7:
        a["ready"] = True
    early = a["ready"] and e.drive>.86 and e.kick and bass>.32 and s.togo>24 and a["meet"]>32
    a["meet"] += b
    if s.drop or early or f.pad["exchange"].pressed:
        a.update(meet=0.,start=e.beats,count=a["count"]+1,feet=[],ready=False,step=0.)
        # Keep the first official crossing above the river even after a cue.
        if s.drop:
            a["count"] = s.drops
            ph = getattr(f.track,"phrases",None)
            if ph:
                a["count"] = sum(p.kind=="chorus" and (i==0 or ph[i-1].kind!="chorus")
                                 for i,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.1) or s.drops
    age,n = a["meet"],e.beats-a["start"]
    launch = max(0.,min(1.,(12-age)/3))
    a["run"] += (s.drive-a["run"])*(1-np.exp(-b/1.2))
    go = max(a["run"]*min(1.,.15+1.55*f.energy),launch)
    a["wind"] += b*(.19+.51*go+.35*bass)
    k = a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    snap = a["snap"] = 0. if e.snap else a["snap"]+b
    # Shorten the span on the approach to the white line.
    approach = np.clip(1-s.togo/26,0,1)
    light = s.light*(1-.78*np.clip(1-s.togo/9,0,1))
    invert = bool(a["count"] and a["count"]%2==0) ^ f.pad["river"].active
    i = a["bank"]
    path = a["route"][int(invert)]
    dist = abs(path)
    front = a["front"]
    scale = a["span"]
    right = path>0
    x,y,z = a["x"],a["y"],a["z"]
    drift = a["wind"]
    # Mist in slanting sheets, sliced out of the frame. A kick lifts
    # the lowest bank. At the crossing two sheets leave the water together.
    surface = y+.37*np.sin(2.6*x+drift)+.33*z+.075*np.sin(z*7-drift)
    level = -.55+.32*np.sin(.51*drift)+.19*bass
    if age<3:
        level = -.93+.87*age
    fog = band(surface-level,(.102+.082*bass)*f.knob["mist"])
    mist = fog*(.33+.27*go+.27*launch)*np.where(z>.7,.8,.37)
    rgb[:,0] += mist*c["fog"][0]
    rgb[:,1] += mist*c["fog"][1]
    rgb[:,2] += mist*c["fog"][2]
    if k<1.3:
        height = y+.48*x-.24*z+1.01-1.91*k
        spray = band(height,.142+.041*go)*(1-.58*k)*(.068+.59*go)*(z>-.72)
        rgb[:,1] += spray
        rgb[:,2] += spray*.81
    # The steel truss and its broken reflection. Bass opens long gaps
    # between bars of reflected sky, the snare throws a wake out in depth.
    rib = a["cross"] & (dist<1.38) & front
    paint(rgb,i,c["iron"],rib*(.54+.41*go))
    w = a["water"]
    current = np.sin(a["wave"]+drift+.43*np.sin(2*drift))
    paint(rgb,w,c["iron"],(current>.88-.28*bass)*(.29+.48*go))
    road = a["roads"]
    reach = z[road]*(-1 if n//8%2 else 1)
    if snap<1.4:
        wake = band(reach+.85-1.53*snap,.16+.10*bass)
        paint(rgb,road,c["frost"],wake*(.12+.54*go)*max(0.,1-.6*snap))
    if go>.15:
        # Piers flick over on the backbeat and the far ends fill with colour.
        offset = 1.04+1.88*min(1.,snap*.96)
        bank = band(dist-offset,.16+.10*launch)*max(0.,1-.63*snap)
        ends = band(dist-2.88,.116+.28*bass+.16*launch)
        if n//16%2:
            ends = band(dist-(1.19+1.55*bass),.195+.106*bass)
        fill = np.maximum(ends*(.55+.32*launch),bank)*go*scale*(front | (launch>.1))
        for side,col in ((right,"east"),(~right,"west")):
            paint(rgb,i,c[col],fill*side)
            pool = (x[road]>0)==(col=="east")
            paint(rgb,road,c[col],pool*band(reach-.41*np.sin(drift),.09+.13*bass)*go*.64*(y[road]>0))
    rgb *= light

    # The lamps move in discrete piano steps before the crossing. The
    # first beat holds them on the line. Then their stride lengthens.
    a["lastnote"] += b
    note = h.note or (h.on and abs(h.pitch-a["pitch"])>.19 and a["lastnote"]>.32)
    if note:
        a.update(lastnote=0.,pitch=h.pitch,step=a["step"]+1)
        a["feet"] = a["feet"][-2:]+[[0.,a["last"],h.pitch]]
    a["pace"] += b*(.13+.28*go)*f.knob["stride"]
    if age<12:
        position = min(3.48,.055+.186*max(0.,age-.85)**1.46*f.knob["stride"])
        if age>8:
            position -= .44*(age-8)
    else:
        waiting = .62+.24*np.cos(.46*a["step"]+.13*t)
        march = 1.69+1.38*np.sin(a["pace"]+.12*a["step"])
        position = -(waiting+(march-waiting)*go)*(1-approach)
    a["last"] = position
    fire = max(.65*h.level,np.exp(-a["lastnote"]/.45))
    face = a["face"]
    i,dist,right = i[face],dist[face],right[face]
    gap = abs(dist-abs(position))
    # Dark glass around each lamp keeps its outline intact in the fog.
    rgb[i] *= (1-.85*band(gap,.31))[:,None]
    for foot in a["feet"]:
        foot[0] += b
        old,at,pitch = foot
        print_ = band(dist-abs(at),.056+.042*pitch)*(gap>.25)
        paint(rgb,i,c["fog"],print_*np.exp(-old/1.35)*s.hero_light)
    a["feet"] = [j for j in a["feet"] if j[0]<3.]
    lamp = band(gap,.142+.068*fire+.125*launch)
    sign = right ^ bool(position<0)
    power = s.hero_light*(.83+.43*fire)
    paint(rgb,i,c["east"],lamp*sign*power)
    paint(rgb,i,c["west"],lamp*(~sign)*power)
    paint(rgb,i,c["line"],band(gap,.032+.031*fire+.185*(age<1))*power)
    paint(rgb,i,c["line"],band(dist,.034+.012*e.thump)*s.hero_light*.84)
    rgb *= min(1.,.3+3.5*f.energy)
