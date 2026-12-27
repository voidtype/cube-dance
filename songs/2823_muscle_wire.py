"""Pleasure Model. A synthetic muscle remembers eight contractions. The lead
sets the gap between each pair of jaws and leaves a hot seam inside the bend.
A kick tugs the tendon, a snare plucks the odd or even crimps. At the drop heat
straightens the wire, then the cold bends snap back in reverse order. Later
the copy comes back inside out and finally both copies pull against each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Pleasure Model (with Former)", "artist":"Noisia", "bpm":115.0, "seconds":258}
SWATCHES = {"steel":"#1831ff", "blue":"#1423a8", "edge":"#b2d1ff", "heat":"#ccff00"}
KNOBS = {"bend":Knob(1.,.5,1.34), "tug":Knob(1.,0.,1.8)}
PADS = {"temper":Pad("fire","heat"), "inside out":Pad("toggle","steel")}
ORDER = (0,4,2,6,1,5,3,7)


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Eight joints, one per half edge. Unwrap the two square frames
    # starting from the left shoulder, with the rear seen through the front.
    side = abs(x)>abs(y)
    ring = np.where(side,np.where(x>0,3-y,7+y),np.where(y>0,1+x,5-x))
    j = np.flatnonzero(abs(z)>.78)
    u = ring[j]
    joint = u.astype(np.int32)%8
    back = z[j]<0
    k = np.flatnonzero(abs(z)<=.78)
    tendon = np.where(y[k]>0,np.where(x[k]>0,2,0),np.where(x[k]>0,4,6))
    return dict(score=Score(), hero=Hero("lead",308,705), j=j, u=(u-joint-.5).astype(np.float32),
                joint=joint, back=back, lane=a.lane[j].astype(np.float32)-.5,
                 k=k, z=z[k], tendon=tendon,
                polarity=np.where(joint%2,1.,-1.).astype(np.float32),
                memory=np.full(8,.42,np.float32), saved=np.zeros(8,np.float32),
                history=[.42]*8, hot=np.zeros(8,np.float32), pull=np.zeros(8,np.float32), t=0.,
                stamp=0, last=.5, age=9., pluck=9., kick=9., heat=99., low=0.,
                beat=0, odd=0, verse=0, copy=0)


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",308,705), t=0., stamp=0, age=9., pluck=9.,
                 kick=9., heat=99., beat=0, verse=0, copy=0, low=0.)
        v["memory"].fill(.42)
        v["history"] = [.42]*8
        v["hot"].fill(0)
        v["pull"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    t = v["t"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["pluck"] += b
    v["age"] += b
    v["heat"] += b
    v["low"] += float((e.rumble-v["low"])*(1-np.exp(-b/.14)))
    v["hot"] *= np.exp(-b/.49)
    v["pull"] *= np.exp(-b/.28)
    if s.drop or f.pad["temper"].pressed:
        v.update(beat=e.beats, heat=0., copy=0, verse=max(1,s.drops))
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["verse"] = max(1,sum(p.kind=="chorus" and (not i or ps[i-1].kind!="chorus")
                              for i,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)))
        v["saved"][:] = v["history"]
        v["hot"].fill(.85)
    n = e.beats-v["beat"]
    act = (n//32+v["verse"])%4
    mirror = (n//8)%2
    a = v["heat"]
    anneal = max(0.,min(1.,(10-a)/2))
    go = max(s.drive,anneal)
    inverse = (v["verse"]==2) ^ f.pad["inside out"].active
    if e.snap:
        v["odd"] ^= 1
        v["pluck"] = 0.
        v["pull"][v["odd"]::2] = 1.
    # Catch pitch steps inside a single held sound as well as separate notes.
    if h.note or (h.on and abs(h.pitch-v["last"])>.21 and v["age"]>.24):
        v.update(age=0.,last=h.pitch)
        target = ORDER[v["stamp"]%8] if act%2==0 else (v["stamp"]*3)%8
        if mirror:
            target = 7-target
        v["stamp"] += 1
        v["history"] = v["history"][1:]+[h.pitch]
        v["memory"][target] = h.pitch
        v["hot"][target] = 1.35
        if v["verse"]>=3 or (n//16%2 and go>.6):
            v["hot"][target^4] = .72
            v["memory"][target^4] = 1.-h.pitch
    # Recover one contraction on each half beat. The lower octave is
    # restrained, the octave above it makes an almost fully open V.
    if 1<=a<7:
        while v["copy"]<min(8,int((a-1)*2)+1):
            q = ORDER[7-v["copy"]]
            v["memory"][q] = v["saved"][7-v["copy"]]
            v["hot"][q] = 1.
            v["copy"] += 1
    j,idx = v["j"],v["joint"]
    hot = v["hot"][idx]
    pitch = v["memory"] if not inverse else 1.-v["memory"]
    low = v["low"]
    tension = float(np.exp(-v["kick"]/.33))*go*f.knob["tug"]
    relax = min(1.,max(0.,(a-.53)*1.8))
    gap = (.095+.21*pitch+.093*low)*f.knob["bend"]
    gap = np.clip((gap-.095*tension)*relax+.062*(1-relax),.048,.39)
    phase = float(np.sin(2.8*t))*.06 if act<2 else float(np.sin(1.6*t))*.14
    swing = float(np.sin(13*v["pluck"]+1.2))*.19
    shift = (swing*v["pull"]*go + phase*(1-e.lift))
    u = v["u"] + v["polarity"]*(shift[idx]+.10*v["lane"])
    if act in (1,3):
        u += v["polarity"]*.11*tension
    if act == 2:
        u += .16*np.sin(t*2.1+idx*1.57)*go
    elif act == 3:
        u += .22*v["polarity"]*go*(1.-tension)
    dist = np.abs(u)
    edge = np.abs(dist-gap[idx])
    back = v["back"]
    power = np.where(back, .036+.19*anneal+.20*go*(n//16%2),1.).astype(np.float32)
    width = .057+.039*go+.029*low+.034*anneal
    jaw = (edge<width)*power
    # Only the alternate black notches close under the snare.
    twang = v["pull"][idx]
    spring = (dist<gap[idx])*(dist>gap[idx]-.14)*power*twang*go
    light = s.light*(.18+.82*max(0.,min(1.,s.togo/8)))
    blue = (.59+.37*go)*jaw*(1-.58*np.minimum(1.,hot))
    silver = (edge<.032)*power*(.20+.46*tension+.09*anneal)
    silver += spring*.75
    # Heat runs between the jaws. A new hot spot completely displaces the blue.
    seam = (dist<gap[idx]+.044)*np.minimum(hot,1.)*power
    if anneal:
        wire = (dist<.38-.16*relax)*power
        seam = np.maximum(seam,wire*anneal*(.88-.40*relax))
    # Later returns swap the hot metal and cold gaps. The last return
    # pulls alternate elbows apart on opposing sides of the frame.
    if anneal and v["verse"]>1:
        alternate = ((idx+int(a*2))%2==0)
        if v["verse"]==2:
            alternate = (dist>.24)
        seam *= np.where(alternate,1.,1-.99*anneal)
        blue = np.maximum(blue,(~alternate)*(dist<.39)*power*anneal*.89)
        silver *= 1-.8*anneal
    seam *= s.hero_light
    face = np.empty((len(j),3),np.float32)
    for i in range(3):
        face[:,i] = (blue*c["steel"][i]+silver*c["edge"][i])*light + seam*c["heat"][i]
    rgb[j] = face
    # Four tension rods through the depth of the machine. A kick hauls
    # their ferrules to the front, and hats expose the retaining clips.
    k,z = v["k"],v["z"]
    travel = abs(z+.72-min(1.48,v["kick"]*2.19))
    ribs = (np.cos(12*z+v["tendon"]*1.57+2*t)>.64)
    bar = (travel<.23+.17*low)*go*max(0.,1-v["kick"])
    pins = ribs*min(1.,e.air*2.3)*go
    echo = v["hot"][v["tendon"]+mirror]*(abs(z-.36)<.31)
    for i in range(3):
        rgb[k,i] = light*(bar*c["steel"][i]+pins*c["blue"][i]+echo*c["heat"][i]*.65)
    rgb *= min(1.,.17+3*f.energy)
