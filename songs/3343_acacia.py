"""Lenguas. A tuft of lime leaves trembles at one end of the thorn branch.
Caramel giraffes bob up to it. A blue tongue feels between the spines on
each call and takes a mouthful on the offbeat. On the drop the two tongues
knot together and drag the entire branch down one cheek of the cube. The
second time they yank it clear round to the floor and the spines fly off."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lenguas", "artist": "Elephant Heart", "bpm": 130.0, "seconds": 201}
SWATCHES = {"hide":"#de570b", "milk":"#ffcc7b", "leaves":"#adf128",
            "tongue":"#3430ff", "curl":"#59baff", "thorn":"#faffc8"}
KNOBS = {"Stretch":Knob(1.,.55,1.5), "Blotches":Knob(1.,.6,1.6)}
PADS = {"Tangle":Pad("hold","tongue"), "Spit":Pad("fire","leaves")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Spread out the front square, starting halfway along the branch.
    u = np.where(cube.posts, np.sign(x)*(2-y), np.where(y>0,x,np.where(x<0,-1,1)*(4-np.abs(x))))
    u = np.where(cube.corners,np.sign(x)*np.where(y>0,1.,3.),u)
    long = cube.rails & (np.abs(z)<np.abs(x))
    face = np.flatnonzero((z>0)&~long)
    side = np.flatnonzero(long)
    neck = np.flatnonzero(cube.posts&(z<0))
    return dict(hero=Hero("voice",300,1120),score=Score(),face=face,u=u[face],side=side,
                outer=z[face]>.95,diag=cube.diagonals[face],back=neck,x=x,y=y,z=z,
                time=0.,drop=0,frombeat=0,call=9.,kick=9.,snap=9.,spit=9.,
                turn=1, nibble=0, hat=False, reach=np.zeros(2),goal=np.zeros(2),
                pull=0.,pitch=.5,low=0.,last=9.)


def spots(y, x, t, k):
    # Broken saddles of different sizes, with a fine cream edge.
    return np.cos(k*(10.4*y+1.3*np.sin(y*5.7+x*4))+t+x*3.6)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,1120),time=0.,drop=0,frombeat=0,call=9.,
                 kick=9.,snap=9.,spit=9.,turn=1,nibble=0,hat=False,pull=0.,low=0.,last=9.)
        v["reach"][:],v["goal"][:] = 0.,0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(drop=s.drops,frombeat=e.beats,pull=0.,nibble=0)
        if f.track and getattr(f.track,"phrases",None):
            ph = f.track.phrases
            v["drop"] = sum(p.kind=="chorus" and (j==0 or ph[j-1].kind!="chorus")
                            for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+s.span*.15) or s.drops
    v["time"] += b
    t = v["time"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["spit"] = 0. if f.pad["Spit"].pressed else v["spit"]+b
    v["last"] += b
    v["call"] += b
    n = e.beats-v["frombeat"]
    mirror = 1-2*(n//8%2)
    duet = t>16 or v["drop"]>0
    second = v["drop"]>=2
    fan = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,fan)
    knot = (v["drop"] and (s.storm>.62 or fan)) or f.pad["Tangle"].held
    k = f.knob["Blotches"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    beat = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["kick"]%1
    hat = .42<beat<.76 and e.air>.065
    if hat and not v["hat"]:
        v["nibble"] += 1
    v["hat"] = hat
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["last"]>.31):
        v["last"],v["pitch"],v["call"] = 0.,h.pitch,0.
        v["turn"] = 1-v["turn"] if duet else 0
        v["goal"][v["turn"]] = .91+.64*h.pitch
    v["goal"] *= np.exp(-b/(.34 if hat else .87))
    v["reach"] += (v["goal"]-v["reach"])*(1-np.exp(-b/.095))
    # A two-beat tug of war. Moving the knot beyond either corner bends
    # the acacia down the post. On the second fall it goes underfoot.
    if knot:
        a = s.since if s.since<990 else t
        phase = (a%4)/4
        ramp = np.sin(phase*2*np.pi)
        force = (.5+.5*low)*min(1.,a/1.5)
        target = mirror*ramp*force*(1.72+.56*(n//16%2))
        if second:
            target = mirror*(1.89-1.86*np.cos(np.pi*a/4))*(.91+.09*low)
        if v["call"]<.35:
            target += (2*v["turn"]-1)*.27
    else:
        target = .08*np.sin(t*1.1)
    v["pull"] += (target-v["pull"])*(1-np.exp(-b/.16))
    pull = v["pull"]
    i,u = v["face"],v["u"]
    y,x = v["y"][i],v["x"][i]
    front = np.zeros((len(i),3),np.float32)
    # Bass rolls the spotted hide up under the jaw. Kicks bend the knees.
    bob = .17*np.sin(1.52*t+x*1.45)+.31*e.thump
    hide = spots(y-bob,x,t*.62,k)
    neck = (np.abs(u)>1.07)&(np.abs(u)<2.96)&((x<0)|duet)&(y<.39+.42*low+bob)
    front += c["hide"]*((hide<.02+.31*low)*neck*(.36+.48*go))[:,None]
    front += c["milk"]*((hide>.02+.31*low)*(hide<.35+.3*low)*neck*(.27+.22*go))[:,None]
    j = v["back"]
    rear = spots(v["y"][j],v["x"][j],t*.76+low*2,k)
    rgb[j] += c["hide"]*((rear<-.42)*((v["x"][j]<0)|duet)*(.15+.24*go))[:,None]
    # Hooves land apart, then skid in. Snare and spit throw the spines
    # along the roof supports and through the sides.
    hoof = np.abs(x)-(.68-.51*min(1.,v["kick"]*1.9))
    front += c["hide"]*((np.abs(u)>3)*(np.abs(hoof)<.24)*max(0.,1-v["kick"])*go)[:,None]
    front += c["milk"]*((np.abs(u)>3)*(np.abs(hoof)<.09)*max(0.,1-v["kick"])*go)[:,None]
    j = v["side"]
    depth = 1-v["z"][j]
    dart = min(v["snap"],v["spit"])
    spin = depth-2.18*dart+.14*np.sign(v["x"][j])*mirror
    ping = (np.abs(spin)<.29)&((v["y"][j]>0)|bool(knot)|(v["spit"]<1))
    rgb[j] += c["leaves"]*(ping*(.28+.42*go))[:,None]
    rgb[j] += c["thorn"]*((np.abs(spin)<.083)*ping*.46)[:,None]
    # Branch, half stripped tuft and individual alternating spines.
    d = (u-pull+4)%8-4
    twig = np.abs(d)<(1.38 if knot else 1.04)
    leaf = (.78-.11*(v["nibble"]%5))*mirror
    tuft = np.abs(d-leaf)<.14+.12*low+.05*hat
    spine = np.sin(19*d+e.crack*2)
    bar = twig & ((v["outer"] & ~v["diag"]) | (spine>.6))
    front += c["leaves"]*(bar*(.18+.23*go+.13*e.crack)+tuft*(.36+.18*hat))[:,None]
    front += c["thorn"]*((spine>.91)*twig*(.21+.45*e.crack))[:,None]
    front *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    rgb *= s.light

    # Tongues thread between the thorns. A tight double curl marks the knot.
    for a, sign in enumerate((-1,1)):
        if a and not duet:
            continue
        reach = (.25+v["reach"][a]+(.41*max(h.level,.38+.36*np.sin(1.57*t)) if a==v["turn"] or not duet else 0.))*f.knob["Stretch"]
        if knot:
            reach = .84+.38*low+.3*fan+.31*v["reach"][a]
            gap = sign*d
        else:
            gap = sign*u-1.14+reach
        band = (gap>-.06)&(gap<reach)&(~v["outer"]|(gap<.39)|(gap>reach-.25)|(np.sin(14*gap)>.08))
        tip = np.abs(gap-.035)<.113
        front[band] *= .09
        front += c["tongue"]*(band*(.65+.28*go))[:,None]*s.hero_light
        front += c["curl"]*(tip*(.46+.42*h.level))[:,None]*s.hero_light
    if knot:
        front += c["thorn"]*((np.abs(d)<.13)*(.33+.19*fan))[:,None]*s.hero_light
    rgb[i] = front
    rgb *= min(1.,.21+3.5*f.energy)
