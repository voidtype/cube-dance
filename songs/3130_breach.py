"""A putty cord is pressed around a steel door. A green fuse turns amber
as the team stacks up. On the drop the rectangle burns through and the
whole door flies backwards through brown dust. Four torches search the
opening, snapping onto the bass. Later breaches spin the door on a hinge,
tip it over and finally shear it into two independently flying halves.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Breach", "artist": "Philth", "bpm": 175.0, "seconds": 362}
SWATCHES = {"clay":"#e5b78d", "beam":"#e6eeff", "ready":"#70ff39", "dust":"#ad5122",
            "fuse":"#ff8404", "steel":"#446074"}
KNOBS = {"focus":Knob(1,.52,1.6), "sweep":Knob(1,.25,1.85)}
PADS = {"breach":Pad("fire","fuse"), "search":Pad("hold","beam")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    side = cube.rails & (abs(x)>abs(z))
    # Distance in edges, clockwise from the bottom left corner
    norm = np.maximum(abs(x),abs(y))
    a, b = x/norm, y/norm
    q = .5*np.where(abs(a)>abs(b),np.where(a<0,1+b,5-b),
                    np.where(b>0,3+a,7-a))
    face = np.flatnonzero(~side & (z>0))
    back = np.flatnonzero(~side & (z<0))
    rails = np.flatnonzero(side)
    return dict(score=Score(), hero=Hero("bass",48,216),
                face=face, q=q[face], rim=(z[face]>.93)&(norm[face]>.93)&~cube.diagonals[face], x=x[face], y=y[face],
                back=back, behind=q[back], rails=rails, depth=1-z[rails],
                dx=x[rails], dy=y[rails], grit=cube.rng.random(len(rails)).astype(np.float32),
                time=0., hand=0., blast=99., count=0, kick=9., snap=9.,
                aim=np.zeros(4), phase=np.array([0.,.8,3.,1.7]),
                glow=np.zeros(4), shot=0, door=0, bass=0.)


def paint(rgb,i,tone,amount):
    k = np.flatnonzero(amount>.01)
    rgb[i[k]] += amount[k,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hand=0.,blast=99.,kick=9.,snap=9.,door=0,count=0,hero=Hero("bass",48,216))
        v["glow"][:] = 0
        v["aim"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["blast"] += dt
    if s.drop or f.pad["breach"].pressed:
        v.update(blast=0., door=v["door"]+1, count=e.beats, hand=0.)
        if s.drop and f.track and f.track.phrase:
            v["door"] = max(1,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
        v["glow"][:] = 1
    t, age, door = v["time"], v["blast"], v["door"]
    count = e.beats-v["count"]
    scene = (count//32+door)%4
    flip = 1-2*(count//8%2)
    burst = np.clip((12-age)/3,0,1)
    go = max(s.drive,burst)
    active = min(1.,.12+3*f.energy)
    wait = min(1.,max(0.,s.togo/8))
    level = active*(.16+.84*wait)*s.light
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    k, slap = v["kick"],v["snap"]
    v["bass"] += (max(h.level,e.rumble)-v["bass"])*(1-np.exp(-dt/.2))
    bass = v["bass"]
    open_door = age<13 or (door and s.storm>.48 and s.togo>20)
    if not open_door:
        v["hand"] = max(min(4.,v["hand"]+dt/42),4*e.lift)
    # Charge. A gloved thumb pats down a piece on each distinct low note.
    i, q = v["face"],v["q"]
    if not open_door:
        if h.note:
            v["hand"] = min(4.,v["hand"]+.024)
        laid = v["hand"]
        tail = (q<laid)&v["rim"]
        paint(rgb,i,c["clay"],tail*(.47+.23*e.thump)*level)
        thumb = abs(q-min(3.94,laid))
        lamp = c["fuse"] if s.togo<8 else c["ready"]
        paint(rgb,i,lamp,(thumb<.06+.056*h.level)*s.hero_light*active)
        # The stack of dark shields grows on opposite posts, a slot between each.
        post = np.minimum(abs(q-.5),abs(q-2.5))
        shield = (post<.48)&~v["rim"]&(abs((q*4)%1-.5)<.24)
        top = -.4+.28*laid+.27*bass+.16*np.sign(v["x"])*flip
        paint(rgb,i,c["steel"],shield*(v["y"]<top)*level*(.68+.48*go))

    # Door travelling through the frame. The upper and lower rails see
    # different arrivals as the hinges give way on subsequent impacts.
    rails,d,x,y = v["rails"],v["depth"],v["dx"],v["dy"]
    if age<4.5:
        lean = (0.,.64*x,.63*y,.54*np.sign(x)*y)[(door-1)%4]
        progress = age*(.92+lean*.8)
        plane = abs(d-progress)
        paint(rgb,rails,c["beam"],(plane<.26)*level)
        paint(rgb,rails,c["fuse"],(plane>=.26)*(plane<.56)*level)
        after = (progress-d)
        cloud = (after>0)*(after<1.4)*(v["grit"]>.42)
        paint(rgb,rails,c["dust"],cloud*level*(1.25-.23*age))
        # Hot rectangle leaves the front, buckles and strikes the rear stop.
        rim = np.clip((.68-age)*2.6,0,1)
        paint(rgb,i,c["beam"],level*rim*(.53+.51*v["rim"]))
        landing = abs(2.-age*(.92+.37*np.sin(v["behind"]*np.pi/2)*(door>1)))
        paint(rgb,v["back"],c["clay"],np.clip(1-landing/.56,0,1)*level*.82)

    # Boots break in from the centre of the sill. A snare pulls a strip
    # of hot metal across the header and sends fragments down the rails.
    strength = level*(.23+.77*go)
    boot = abs(abs(q-3.5)-min(.83,k*.96))
    paint(rgb,i,c["fuse"],(boot<.135+.048*bass)*max(0.,1-k)*strength)
    shard = abs(q-(1.5+flip*(min(1.,slap)*1.4-.7)))
    paint(rgb,i,c["clay"],(shard<.27)*max(0.,1-slap)*strength)
    depth = np.where(y>0,1.84*slap,2.34*k)
    paint(rgb,rails,c["dust"],(abs(d-depth)<.285)*strength*1.3)
    grit = abs((d*1.7-t*.21+x*.33)%1-.5)
    paint(rgb,rails,c["dust"],(grit<.09+.05*bass)*(v["grit"]>.27)*strength)
    # Each attack hands the search to a different torch. The lights
    # hold the last four aim points between growls in the sub.
    v["glow"] *= np.exp(-dt/.88)
    if h.note:
        v["shot"] += 1
        j = (0,3,1,2)[v["shot"]%4]
        v["aim"][j] = (h.pitch-.45)*.95
        v["glow"][j] = 1.
    v["phase"] += dt*f.knob["sweep"]*(.27+.55*go)*np.array([.67,1.06,.83,1.37])
    angle = v["phase"]
    if scene==1:
        angle = angle[0]+np.arange(4)*1.57
    elif scene==2:
        angle = angle[2]+np.array([0,3.14,3.14,0])
    elif scene==3:
        angle = angle+flip*np.arange(4)*.84
    aim = .34*np.sin(angle)*flip+.36*v["aim"]
    if age<2:
        aim *= age/2
    # One lamp owns the last half of an edge and the first half of the
    # next. Sweep through the corner and onto the neighbouring wall.
    search = max(float(open_door),float(f.pad["search"].held))
    intensity = search
    for j in range(4):
        gap = abs(q-j-aim[j])
        gap = np.minimum(gap,4-gap)
        on = v["glow"][j]
        w = (.066+.048*bass+.05*burst+.043*on)*f.knob["focus"]
        cone = (gap<w)*(.38+.21*bass+.37*on+.21*burst)
        paint(rgb,i,c["beam"],cone*intensity*active*s.hero_light*wait*(1-.66*on*(gap<.095)))
        paint(rgb,i,c["ready"],(gap<.066+.042*on)*on*s.hero_light*active*.85)
    # Dust caught by the torches has a warm edge on the cut steel.
        if search:
            paint(rgb,i,c["dust"],(gap>w)*(gap<w+.071)*v["rim"]*level*.95)
    # The silhouettes of the four lamps in the dust at the far wall.
    u = v["behind"]
    pool = abs(u-np.rint(u)-.24*np.sin(t*.54+np.rint(u)*flip))
    paint(rgb,v["back"],c["steel"],(pool<.052+.054*bass)*strength*(.21+.56*search))
