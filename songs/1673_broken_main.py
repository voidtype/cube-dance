"""Breach under the high street. The road bucks in slabs over a water main.
A yellow roadworks lamp warns in vain. Every high whistle pierces the tarmac
and the snare sends the leak arcing back. On the first break a single dirty
jet holds the spinning road aloft. Two jets seesaw it, then a whirlpool takes it."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Breach - The Upbeats Remix", "artist": "Black Sun Empire, The Upbeats", "bpm": 174.0, "seconds": 296}
SWATCHES = {"tar":"#34307b", "mud":"#bf5a12", "foam":"#ffefc6",
            "water":"#06bcbd", "lamp":"#ffcd00"}
KNOBS = {"pressure":Knob(1.,.45,1.45), "wobble":Knob(1.,.3,1.8)}
PADS = {"rupture":Pad("fire","foam"), "detour":Pad("toggle","lamp")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Angular position of the lifted road, with a different fracture on each strip.
    i = np.flatnonzero(z>.32)
    angle = np.arctan2(x[i],z[i])
    fissure = .065*np.sin(angle*13)+.055*np.cos(21*angle+6*y[i])
    return dict(hero=Hero("lead",365,1250),score=Score(),
                face=(i,x[i],y[i],z[i],angle,fissure,cube.diagonals[i],cube.posts[i]),
                t=0., roll=0., kick=9., snap=9., jet=99., hole=1, whistle=9.,
                pitch=.5, start=0, count=0, low=0., arc=1, flight=0., lamp=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",365,1250), kick=9., snap=9., jet=99.,
                 whistle=9., start=0, count=0, low=0., flight=0., lamp=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["rupture"].pressed:
        v.update(jet=0., roll=0., start=e.beats, count=v["count"]+1)
        if s.drop and f.track and f.track.phrase and f.track.elapsed is not None:
            v["count"] = max(1,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                   for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    else:
        v["jet"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if e.snap:
        v["arc"] *= -1
        v["snap"] = 0.
    else:
        v["snap"] += b
    v["whistle"] += b
    if h.note or (h.on and v["whistle"]>.25 and abs(h.pitch-v["pitch"])>.16):
        v.update(whistle=0., pitch=h.pitch, hole=-v["hole"])
    n = e.beats-v["start"]
    v["t"] += b
    t,k,p,jam = v["t"],v["kick"],v["snap"],v["jet"]
    burst = min(1., max(0.,(12-jam)/3))
    go = max(s.drive,burst)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    # Pressure under an intact street, then free flight until the beat relents.
    goal = max(burst,s.storm if v["count"] and go>.4 else 0.)
    v["flight"] += (goal-v["flight"])*(1-np.exp(-b/(.47 if goal>v["flight"] else 3.)))
    fly = v["flight"]
    act = (v["count"]-1+s.scene)%3
    flip = (-1 if n//8%2 else 1)*(-1 if f.pad["detour"].active else 1)
    v["roll"] += b*(.11+(.39+.72*low)*fly)*(-1 if act==2 else 1)
    r = v["roll"]
    i,x,y,z,a,fracture,lace,post = v["face"]
    near = np.where(z>.63,1.,.43).astype(np.float32)
    base = ~post & (y<0)
    roof = ~post & (y>0)
    # Manhole domes under the kick. Paint and road move as one jagged plane.
    radial = abs(x-.21*flip)+.62*(1-z)
    shock = np.clip(1.2-abs(radial-1.84*k)*3.1,0,1)
    crown = (.12+.34*go*low+.34*go*shock)*np.maximum(0.,1-radial*.57)
    tilt = (.16*np.sin(a-r)+.12*x*np.sin(1.7*r))*f.knob["wobble"]
    if act==1:
        tilt += .23*x*np.cos(2*r)
    if act==2:
        tilt -= .41*np.maximum(0.,np.cos(r*1.45-.9*x))
    height = -1+crown*(1-fly)+fly*(1.98+tilt)
    plane = y-height+fracture
    street = np.clip((.22+.07*low-abs(plane))*16,0,1)
    paint = (np.sin(16*a-5*r*fly)>.09) & ~lace
    road = street*(.74+.38*go+.34*burst)
    out = c["tar"]*road[:,None]
    stripe = road*paint
    # Open seam under the road. The bass splits it into two travelling mouths.
    crack = np.abs(radial-.31-.81*low-.14*np.sin(3*r+a))
    mouth = np.clip((.31+.12*go-crack)*12,0,1)*base
    out += c["water"]*((.4+.55*go)*mouth)[:,None]
    out += c["foam"]*(shock*base*(.27+.55*go))[:,None]
    # One thick column, two opposing fountains, or a folding waterspout.
    primary = x*flip>0
    reach = .21+.36*low*go+.33*go*e.thump
    head = reach+fly*(2.17-reach)
    if act==1:
        head = head-.46*fly*(1+x*np.cos(2*r))
    elif act==2:
        head = head-.5*fly*(1+np.sin(r*2+a))
    strength = np.where(primary,1.,.055+.86*fly*(act==1)).astype(np.float32)
    poured = (post & (1+y<head*f.knob["pressure"]))*strength
    air = np.sin(13*y+4*x+8*z-6*t+3*np.sin(4*y-3*t))
    core = poured*(.48+.45*go+.31*burst)
    out += c["mud"]*(core*(.68+.31*air))[:,None]
    out += c["foam"]*(core*(air>.31)*.66)[:,None]
    # A fine whistle punches one of seven holes. Its jet travels up the nearest post.
    age = v["whistle"]
    pin = (round(6*v["pitch"])+1)*.108*v["hole"]
    hiss = np.clip((.18-abs(x-pin))*17,0,1)*base
    stream = (x*v["hole"]>0)*post*np.clip(1.6-abs(1+y-1.86*age)*6,0,1)
    note = max(h.level,np.exp(-age/.68))
    # Every snare throws a white cap. It comes down the opposite post.
    parabola = 1.93*max(0.,1-(p-1)**2)
    spray = np.clip(1.35-abs(1+y-parabola)*4.7,0,1)*post*(p<2)
    spray *= np.where((x*v["arc"]>0)==(p<1),1.,.34)
    out += c["water"]*(spray*(.4+.61*go))[:,None]
    if go>.52 and not burst:
        # Only the whiskers from a hard break reach the lintel before it gives way.
        mist = roof & (abs(x-v["arc"]*(1-1.8*p))<.21) & (p<1.1)
        out += c["water"]*(mist*(go*.72))[:,None]
    if burst:
        spray_top = roof*(np.sin(5*a-3*r)>.08)
        out += c["water"]*(spray_top*burst*.8)[:,None]
    # The obstruction lamp keeps its own two-beat cadence above the flood.
    if e.beat and n%2==0:
        v["lamp"] = 1.
    v["lamp"] *= np.exp(-b/.62)
    beacon = base & (x*flip<-.77) & (z>.78) & ~lace
    out[beacon] = c["lamp"]*(.39+.61*v["lamp"])
    stripe[beacon] = 0.
    dim = s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    out *= dim
    # Keep the broken yellow centre line legible through the froth.
    line = np.minimum(1.,stripe)
    out *= (1-.92*line)[:,None]
    out += c["lamp"]*(line*dim)[:,None]
    out += c["foam"]*((hiss+stream)*note*s.hero_light)[:,None]
    rgb[i] = out*(near*min(1.,f.energy*3.8))[:,None]
