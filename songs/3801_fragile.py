"""Moving day. A mint crate with a cross at each packed corner. The bass
shifts its weight and the kick bounces it off the floor of the van. Each
melodic attack pulls out another length of pink FRAGILE tape, a clap cuts it.
On the first drop the box tips and two strips peel off the front corners.
On the second a crate inside it falls the other way. Later the contents
shake loose and rebound faster than the box itself.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Moving","artist":"The Maghreban","bpm":126.0,"seconds":350}
SWATCHES = {"carton":"#00d886","fold":"#00825b","tape":"#ff0763","label":"#ffcbcf","chip":"#aeffe1"}
KNOBS = {"Slack":Knob(1,.45,1.55),"Load":Knob(1,.45,1.5)}
PADS = {"Rip":Pad("fire","tape"),"Invert":Pad("toggle","carton")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    face = np.flatnonzero(z>.75)
    # Four sides, equal steps round the front. The packing tape folds
    # around the corner blocks without changing its stripe spacing.
    u = x[face]/np.maximum(abs(x[face]),abs(y[face]))
    v = y[face]/np.maximum(abs(x[face]),abs(y[face]))
    p = np.where(abs(u)>=abs(v),np.where(u>0,1.5+v*.5,3.5-v*.5),
                 np.where(v>0,2.5-u*.5,.5+u*.5))
    side = np.flatnonzero(cube.rails & (abs(x)>.75)&(abs(z)<.76))
    back = np.flatnonzero(z<-.75)
    return dict(hero=Hero("lead",305,940),score=Score(),front=face,p=p.astype(np.float32),
                diag=cube.diagonals[face],side=side,d=z[side],upper=y[side]>0,right=x[side]>0,
                back=back,X=x[back],Y=y[back],age=9.,pitch=.4,tape=0.,pull=0.,left=0.,
                throw=99.,clock=0.,kick=9.,clap=9.,bass=0.,slide=0.,speed=0.,origin=0,
                tilt=0.,angle=0.,turn=1, hits=0, start=0, load=0,block=-1)


def put(rgb,i,tone,level):
    j = np.flatnonzero(level>.02)
    if j.size:
        pick,b = i[j],level[j].astype(np.float32)
        for k in range(3):
            rgb[pick,k] += tone[k]*b


def wrap(d):
    return d-4*np.rint(d*.25)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",305,940),age=9.,throw=99.,kick=9.,clap=9.,slide=0.,
                 speed=0.,hits=0,start=0,tilt=0.,angle=0.,pull=0.,tape=0.,left=0.,block=-1,load=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["clock"] += dt
    v["throw"] += dt
    v["age"] += dt
    t = v["clock"]
    if s.drop or f.pad["Rip"].pressed:
        v.update(throw=0.,origin=v["tape"],start=e.beats,load=s.drops,hits=0,block=-1)
        if s.drop and f.track and f.track.phrase:
            v["load"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    q = v["throw"]
    rip = min(1.,max(0.,(12-q)/3))
    go = max(s.drive,rip)
    n = e.beats-v["start"]
    double = (v["load"]>=2) != f.pad["Invert"].active
    act = (s.scene+int(double))%4
    reverse = 1-2*(n//8%2)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    k,a = v["kick"],v["clap"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.095))
    bass = v["bass"]
    if e.kick:
        v["hits"] += 1
        v["speed"] += reverse*(1.3 if v["hits"]%2 else -.92)*go
    # Load shifts against the stops, bounces and settles on its suspension.
    target = (.64-bass)*reverse*.61*f.knob["Load"]
    for _ in range(3):
        hstep = min(dt,.2)/3
        v["speed"] += ((target-v["slide"])*44-6*v["speed"])*hstep
        v["slide"] += v["speed"]*hstep
        if abs(v["slide"])>.36:
            v["slide"] = np.sign(v["slide"])*.36
            v["speed"] *= -.36
    slip = v["slide"]
    # Change the edge carrying the weight. A kicked box lands hard, then
    # rocks on its next corner. The last verses turn it twice as fast.
    if n//8!=v["block"]:
        v["block"] = n//8
        v["turn"] = (-1 if double else 1)*(1-2*(n//16%2))
    if s.drop or (e.kick and go>.38 and (rip or v["hits"]%(2 if double else 4)==0)):
        v["angle"] += v["turn"]*(1 if act!=3 else 2)
    v["tilt"] += (v["angle"]-v["tilt"])*(1-np.exp(-dt/(.19 if rip else .32)))
    bounce = max(0.,1-k)*np.sin(min(1.,k)*np.pi)*go
    # Runners on the van floor and the roof braces overhead. Each clap
    # snaps the paired braces outwards. Hats pick up the serrated edges.
    i,d = v["side"],v["d"]
    direction = np.where(v["right"],1.,-1.) if n//16%2 else reverse
    truck = d*direction
    rubber = abs(truck-1.38*slip)<.15+.21*bass
    put(rgb,i,c["fold"],(~v["upper"])*rubber*go*.87)
    if k<1.1:
        bump = abs(truck-.69+1.54*k)<.31
        put(rgb,i,c["carton"],bump*(~v["upper"])*go*(1-.59*k))
    if a<1:
        cut = abs(abs(d)-.82*a)<.21
        put(rgb,i,c["label"],cut*v["upper"]*(1-a)*(.29+.53*go))
    tooth = np.cos(29*d+np.pi*(n%2))>.55
    put(rgb,i,c["tape"],v["upper"]*tooth*min(1.,e.air*2.8)*(.3+.7*go))
    # Rear view of the cargo. The cross braces change diagonal at impact.
    i = v["back"]
    line = v["X"]+(1 if v["hits"]%2 else -1)*v["Y"]
    slat = abs(line-slip*2)<.15+.13*bass
    put(rgb,i,c["fold"],slat*go*(.6+.32*bass))
    if rip:
        put(rgb,i,c["tape"],(abs(abs(line)-1.35)<.19)*rip*.65)
    # Four mint L-shaped corner protectors and X stamps. The weight
    # compresses two, stretching the opposite pair. The opposite corner
    # can come away altogether when the tape is loose.
    i,p = v["front"],v["p"]
    corner = p-v["tilt"]-.29*bounce
    near = np.rint(corner)
    arm = corner-near
    bottom = (near%4<1.5)
    shift = slip*np.where(bottom,1.,-1.)
    bent = arm-shift
    length = .10+.084*go+.071*bottom*bass+.042*rip
    packing = (abs(bent)<length)&((near%4!=2)|(go>.54))
    notch = (abs(bent)>.047)|v["diag"]|(abs(arm)<.027)
    put(rgb,i,c["carton"],packing*notch*(.55+.37*go+.22*bounce))
    put(rgb,i,c["chip"],(abs(abs(bent)-length)<.026)*(.35+.53*bounce))
    if double and go>.4:
        loose = wrap(p+v["tilt"]+.25+2*slip)
        put(rgb,i,c["fold"],(abs(abs(loose)-.83)<.135)*go)
    if a<.92:
        blade = abs(wrap(p-v["angle"]-1.5))
        put(rgb,i,c["label"],(abs(blade-1.85*a)<.18)*(1-a)*(.38+.5*go))
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.28*h.shine)
    # The dispenser pulls a measured strip on every note. A dark cut
    # between the teeth makes the roll readable against the moving box.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.14 and v["age"]>.21):
        v["age"],v["pitch"] = 0.,h.pitch
        step = (.21+.74*h.pitch)*f.knob["Slack"]
        v["pull"] += step*reverse
        v["left"] = min(1.44,v["left"]+step)
    if e.snap:
        v["left"] *= .44
    v["left"] = max(.31,v["left"]-dt*.085)
    v["tape"] += (v["pull"]-v["tape"])*(1-np.exp(-dt/.12))
    head = v["tape"]+.14*np.sin(1.57*t)
    rise = max(h.level,np.exp(-v["age"]/.32))
    gap = wrap(head-p)*reverse
    strip = (gap>0)&(gap<v["left"]+.14*go)
    tooth = np.cos(29*gap)>-.08
    rgb[i[strip]] *= .09
    put(rgb,i,c["tape"],strip*tooth*(.7+.43*rise)*s.hero_light)
    put(rgb,i,c["label"],(abs(gap)<.059+.054*rise)*(.66+.52*rise)*s.hero_light)
    if rip:
        # The seal tears in two, one loose end accelerating past the other.
        for sign in (-1,1):
            end = v["origin"]+sign*(.18+q*(.67+.19*sign))*(1.35 if double else 1)
            lag = sign*wrap(end-p)
            tape = (lag>0)&(lag<1.18)
            band = tape & (np.cos(22*lag)>-.31)
            rgb[i[band]] *= 1-.94*rip
            put(rgb,i,c["tape"],band*1.2*rip*s.hero_light)
            put(rgb,i,c["chip"],(abs(lag)<.075)*rip*s.hero_light)
    rgb *= min(1.,.23+f.energy*3)
