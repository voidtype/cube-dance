"""Into Black. A roller paints the lit frame out of existence one beam at a time.
Only the last wet corner catches light before it too is rolled over. A giant
black plate turns where it used to be. Bass rocks the plate, kicks drive it
edge on into the lamp, snares scrape it and a high whine draws a bright burr.
It folds in two on the second drop and breaks into slats on the last."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Into Black", "artist": "Emperor", "bpm": 172.0, "seconds": 325}
SWATCHES = {"steel": "#b0b9d1", "lamp": "#fffcf2", "gunmetal": "#554a88", "nick": "#d8ccff"}
KNOBS = {"tilt": Knob(1.,.2,1.7), "nap": Knob(.5,0.,1.)}
PADS = {"gouge": Pad("fire","lamp"), "fold": Pad("hold","gunmetal")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # One brush stroke from the right foot up to the lintel, across and back down.
    vertical = abs(y)<abs(x)
    path = np.where(vertical, np.where(x>0,1+y,5-y), np.where(y>0,3-x,7+x))*.5
    grain = np.empty(cube.n,np.float32)
    for part in cube.runs:
        grain[part] = cube.rng.random()
    return dict(score=Score(), hero=Hero("lead",300,830), x=x, y=y, z=z, path=path,
                near=z>.74, inside=abs(z)<.74, grain=grain, fleck=cube.rng.random(cube.n).astype(np.float32),
                diagonal=cube.diagonals, t=0., roll=0., turn=0., kick=8., scrape=8.,
                burr=8., count=0, base=0, step=0., lean=0., coat=0, facing=1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",300,830),t=0.,roll=0.,turn=0.,kick=8.,scrape=8.,
                 burr=8.,count=0,base=0,step=0.,lean=0.,coat=0,facing=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v["base"],v["coat"],v["turn"] = e.beats,s.drops,0.
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["coat"] = max(s.drops, sum(p.kind=="chorus" and (not k or phrases[k-1].kind!="chorus")
                                     for k,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.15))
    v["t"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["scrape"] = 0. if e.snap or f.pad["gouge"].pressed else v["scrape"]+b
    if e.snap:
        v["facing"] *= -1
    if h.note:
        v["count"] += 1
        v["burr"] = 0.
        v["step"] = min(.34,v["step"]+.12+.13*h.pitch)
    else:
        v["burr"] += b
    v["lean"] += (e.rumble-v["lean"])*(1-np.exp(-b/.17))
    t,coat,n = v["t"],v["coat"],e.beats-v["base"]
    slam = min(1.,max(0.,(12-s.since)*.25))
    go = max(s.drive,slam)
    plate = coat and (s.since<22 or (s.storm>.58 and s.togo>16))
    lift = min(1.,max(0.,(16-s.togo)/16))
    x,y,z = v["x"],v["y"],v["z"]
    face,grain = v["near"],v["grain"]
    wet = f.knob["nap"]
    k = v["kick"]
    scrape = v["scrape"]
    sing = max(h.level,np.exp(-v["burr"]/.38))
    lamp = np.zeros_like(x)
    if not plate:
        # The roller leaves a slit of varnish, and the bass pushes its handle.
        # Return with a fresh coat from the other end every four bars.
        speed = (.095+.15*go)*(.62+.75*e.rumble)
        v["roll"] += b*speed
        line = v["path"] if int(v["roll"]/4)%2==0 else 4-v["path"]
        at = v["roll"]%4
        if lift:
            at = .35+3.65*lift
        length = line-at-.12*e.thump
        ahead = (length>0) & face
        toward = np.clip(1.15-.39*length,0,1)
        bare = (grain<.38+.20*go) | (length<.54) | v["diagonal"]
        steel = ahead*bare*(.14+.34*toward+.21*e.thump)
        lamp = (abs(length)<.095+.09*sing)*face*(.65+.55*sing)
        drops = (length<0) & (length>-.5) & (v["fleck"]<wet*.24)
        ink = (drops*face+.65*(v["inside"] & (abs(z-.65+1.8*k)<.28)))*go
        # Stray scratches in the lamp behind the newly covered beams.
        stripes = (grain>.58) & (abs(x-y+.42*np.sin(t*.31))<.65)
        ink += stripes*(z<-.75)*go*.44
        ink += (abs(line-3.65+scrape*2.4)<.38)*face*go
        for j in range(3):
            rgb[:,j] = steel*c["steel"][j] + ink*c["gunmetal"][j]
    else:
        # A polished edge is only visible at grazing incidence. Rotate a
        # plane about a point just behind the front and cut a bevel on one lip.
        move = v["step"]*(1-np.exp(-b/.34))
        v["step"] -= move
        v["turn"] += (1-2*((n//8)%2))*(b*(.10+.21*v["lean"])*f.knob["tilt"] + move)
        theta = v["turn"] + .21*e.thump
        fold = f.pad["fold"].held or (coat==2) != bool(s.scene%2)
        a = abs(x)*1.85-.92 if fold else x
        if n//16%2:
            a,y = y,a
        d = a*np.cos(theta)+y*np.sin(theta)+(.95-z)*(.28*np.sin(.6*t)+.14)
        d += .29*np.cos(t*.8)+.33*(v["lean"]-.5)
        if coat>=3:
            # Three broken plates rotate as one, with black gutters between.
            d -= 1.16*np.rint(d/1.16)
        fat = (.31+.18*v["lean"]+.21*slam) if coat<3 else .23+.1*slam
        edge = abs(d)-fat
        rim = np.clip(1.5-abs(edge)*(12 if coat<3 else 16),0,1)
        shade = ((edge>0)&(edge<.21+.09*wet))*(grain<.44+.15*go)
        # The plate obscures every scratch inside the perimeter.
        score = abs((x+.55*z)*v["facing"]+y+1.75-3.8*scrape)
        scuff = (edge>0)*(score<.45)*(grain<.74)*go
        kick = (abs(edge-1.3*k)<.16)*(k<.86)*go
        weight = np.where(face,.94,(grain<.43)*.36)
        ink = (shade*.83+rim*(.62+.42*slam)+kick*.81)*weight
        steel = (rim*(d<0)*(.46+.27*e.thump)+scuff*.57)*weight
        # The newly exposed underside catches a second, wider reflection
        # until the plate has turned out of the lamp.
        if coat<3 and slam:
            bevel = np.clip((.33-abs(edge+.14))*13,0,1)*slam
            ink += bevel*np.where(face,.72,.28)
            steel += bevel*face*.18
        for j in range(3):
            rgb[:,j] = ink*c["gunmetal"][j]+steel*c["steel"][j]
        # Each distinct note changes which lip carries the lamp.
        lip = (d>0)==bool(v["count"]%2)
        lamp = face*lip*(abs(edge)<.052+.077*sing)*(.49+.46*sing)
        if s.since<2:
            lamp += face*(abs(edge)<.09)*(.8-.4*s.since)
    rgb *= s.light*(1-.76*lift**2)*(.96-.2*sing)
    rgb += (lamp*s.hero_light)[:,None]*(c["nick"] if plate else c["lamp"])
    np.minimum(rgb,.86,out=rgb)
    rgb *= min(1.,.24+3*f.energy)
