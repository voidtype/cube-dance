"""A leaking water clock of green ice. The high tone swells a pearl under a
lip and lets it fall, leaving a splash in the lower bowl. A pink leak steals
each collected hour. The kick rocks the bowl and the snare cracks the lip.
The first drop knocks out the plugs, sending the whole reservoir down in
ropes of water. At the next drop the missing hours run back up the glass.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Lost Hours", "artist":"Icicle", "bpm":174.0, "seconds":318}
SWATCHES = {"glass":"#006958", "pool":"#00dc81", "pearl":"#dcffbd", "leak":"#ff1475"}
KNOBS = {"gravity":Knob(1,.45,1.8), "tide":Knob(1,.15,1.55)}
PADS = {"pearl":Pad("fire","pearl"), "invert":Pad("toggle","leak")}


def reset(v):
    v.update(hero=Hero("lead",290,535), beads=[], spray=[], time=0., kick=9., snap=9.,
             ring=0., level=.37, turn=0, beat=0, phase=0., pitch=.5, wait=9., reverse=False,
             surge=99., head=0, ripple=0.)


def setup(cube):
    at = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    sides = np.flatnonzero(cube.posts|cube.corners)
    rail = np.flatnonzero(cube.rails)
    face = abs(z[rail])>abs(x[rail])
    # Distance from the middle of each bowl. The ends turn back into depth.
    u = np.where(face,abs(x[rail]),2-z[rail])
    v = dict(score=Score(), i=sides, front=z[sides]>0, right=x[sides]>0,
             y=(1-y[sides])*.5, lane=at.lane[sides].astype(np.float32), 
             j=rail, below=y[rail]<0, u=u, hand=np.sign(x[rail]), 
             railgrain=at.grain[rail], glass=(abs(x[sides])+abs(z[sides]))>1.87,
             bank=np.where(z[sides]>0,1.,.33).astype(np.float32))
    reset(v)
    return v


def emit(rgb,i,c,a):
    j = np.flatnonzero(a>.012)
    k,p = i[j],a[j].astype(np.float32,copy=False)
    for m in range(3):
        rgb[k,m] += p*c[m]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        reset(v)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["wait"] += b
    v["surge"] += b
    if e.beat:
        v["beat"] += 1
    if s.drop:
        chapter = s.drops
        if f.track and f.track.phrase:
            parts = f.track.phrases
            chapter = max(chapter,sum(p.kind=="chorus" and (not k or parts[k-1].kind!="chorus")
                         and p.time<=(f.track.elapsed or 0)+s.span*.25 for k,p in enumerate(parts)))
        v.update(beat=0, surge=0., reverse=chapter%2==0, phase=0.,level=.1,
                 beads=[], spray=[], head=1)
    age,n,t = v["surge"],v["beat"],v["time"]
    act = n//32%4
    swelling = min(1., max(0.,(11-age)/3))
    go = max(swelling,s.drive)
    inverted = (v["reverse"] and (s.storm>.5 or age<16)) ^ f.pad["invert"].active
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+b
    if e.snap:
        v["turn"] = 1-v["turn"]
    if e.kick:
        v["ring"] += .75 if n//8%2 else -.75
    v["ripple"] += (v["ring"]-v["ripple"])*(1-np.exp(-b/.38))
    kick = max(0.,1-v["kick"]/.86)
    snap = max(0.,1-v["snap"]/1.12)
    speed = f.knob["gravity"]
    # Beads keep their own size and flight time until impact. A change of
    # pitch under a held tone also releases one, on the opposite side.
    note = h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["wait"]>.31)
    if note or f.pad["pearl"].pressed or s.drop:
        v["head"] = 1-v["head"]
        v["pitch"],v["wait"] = h.pitch,0.
        v["beads"].append([0.,v["head"],h.pitch])
        if s.drop or f.pad["pearl"].pressed or (go>.6 and n//16%2):
            v["beads"].append([-.16,1-v["head"],1-h.pitch])
    v["beads"] = v["beads"][-8:]
    i,y,right = v["i"],v["y"],v["right"]
    if inverted:
        y = 1-y
    pearl = np.zeros_like(y)
    trail = np.zeros_like(y)
    for bead in v["beads"]:
        bead[0] += b*speed*(.48+.37*go+.18*bead[2])
        a,side,pitch = bead
        if a>=1.:
            v["spray"].append([0.,side])
            v["level"] = min(.92,v["level"]+.125)
        elif a>=0:
            gap = .049+.92*a*a-y
            radius = .075+.048*pitch
            ball = np.clip(1.6-abs(gap)/radius,0,1)*(right==side)
            np.maximum(pearl,ball,out=pearl)
            tail = np.clip(1-gap/(.12+.27*a),0,1)*(gap>0)*(right==side)
            np.maximum(trail,tail,out=trail)
    v["beads"] = [q for q in v["beads"] if q[0]<1.]
    v["level"] = max(.06,v["level"]-b*(.038+.108*e.rumble))
    v["phase"] += b*speed*(.18+.67*go+.46*e.rumble)
    phase = v["phase"]
    # The line of wet glass is only on the outside rods. Water clings in
    # globs, then necks down almost to nothing between ropes of falling water.
    low = .04+.14*v["level"]+.16*kick*f.knob["tide"]
    water = (1-y<low)&v["front"]
    channel = (right==bool(n//8%2))
    bias = .23*np.sin(phase*1.63)*channel
    flow = np.sqrt(np.maximum(.0,y))*(2+int(act==2))+bias-phase
    if act==1:
        flow += np.where(right, .37, -.21)*np.sin(phase*1.4)
    if act==3:
        flow += v["lane"]*.51
    twist = abs(flow-np.rint(flow))
    rope = twist<.048+.062*e.rumble+.14*swelling
    jet = (v["front"]|((n//16%2==1)&channel&(y>.42)))&rope
    open_gate = (y<.25+age*1.4) if age<1 else (channel|v["glass"]|(s.storm>.6))
    emit(rgb,i,c["glass"],water*(v["glass"]|channel|(kick>.42))*(.56+.46*e.rumble))
    emit(rgb,i,c["pool"],jet*open_gate*v["bank"]*(.22+.61*go+.26*swelling))
    emit(rgb,i,c["glass"],trail*v["front"]*.88)
    # The first falling sheet peels away in a single ragged front.
    if age<1.7:
        edge = age*1.08+.17-.19*v["lane"]-y
        emit(rgb,i,c["pool"],(edge>0)*(edge<.48)*v["bank"]*.78)
        emit(rgb,i,c["pearl"],(abs(edge)<.065)*v["front"]*.64)
    j,u,hand = v["j"],v["u"],v["hand"]
    basin = v["below"]^inverted
    # The ink-pink hole in the basin rolls on impact and drains it.
    rock = .54*np.sin(v["ripple"]+.32*t)*f.knob["tide"]
    leak = abs(u*hand-rock)
    length = .42+.39*v["level"]+.29*go+.22*swelling
    # A dry patch grows behind the leak. Rocking the vessel pours the
    # remainder into the far end and leaves the near lip bare.
    rim = basin&(u<length-.35*hand*rock)&(leak>.16+.13*(1-kick))
    ripple = .57+.28*np.sin(9*u+hand*phase*2)+.15*v["railgrain"]
    emit(rgb,j,c["pool"],rim*ripple*(.54+.34*go+.32*kick))
    emit(rgb,j,c["leak"],basin*(leak<.062+.128*e.rumble)*(.48+.41*e.rumble))
    # Hoop waves expand away from the foot of the struck post.
    spray = np.zeros_like(u)
    v["spray"] = v["spray"][-5:]
    for splash in v["spray"]:
        splash[0] += b
        elapsed,side = splash
        dist = abs(u*hand-(1 if side else -1))
        ring = np.clip(1.5-abs(dist-elapsed*1.6)/.14,0,1)*max(0.,1-elapsed)
        np.maximum(spray,ring,out=spray)
    v["spray"] = [a for a in v["spray"] if a[0]<1.]
    emit(rgb,j,c["pearl"],spray*basin*.72)
    # The reservoir splits from a different end on alternating snares.
    fracture = abs(u*hand-(1 if v["turn"] else -1)*(1-2.35*snap))
    opening = (hand>0)==bool(v["head"])
    lip = (~basin)&(u<.84+.45*go)&(u>.48-.35*swelling)
    lip &= opening | (u>.8) | (swelling>0.) | (snap>.53)
    emit(rgb,j,c["glass"],lip*(.72+.4*go))
    emit(rgb,j,c["pool"],lip*(u>.73)*(.44+.32*h.level+.35*swelling))
    emit(rgb,j,c["pearl"],(~basin)*(fracture<.35)*snap*.78)
    if inverted:
        emit(rgb,j,c["leak"],(~basin)*(fracture<.22)*.74*go)
    rgb *= s.light*(.26+.74*min(1.,max(0.,s.togo/8)))
    # One suspended bead grows under the plug while the pitch holds.
    poised = (y<.052+.064*h.level)&(right!=v["head"])
    pearl = np.maximum(pearl,poised*(.41+.49*h.level))
    emit(rgb,i,c["pearl"],pearl*v["front"]*s.hero_light*.85)
    rgb *= (.78+.12*swelling)*min(1.,.18+3.8*f.energy)
