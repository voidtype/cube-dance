"""My House, a cutaway through a clay termite mound. The queen swells with
the bass below two staircases. Stabs open peach nurseries and purple fungus
rooms one by one, each with a worker on its way home. The drop pulls the
walls apart to expose a chimney. The kick pumps ivory air up the shaft and
the clap blows it out through the eaves. Later the two chimneys breathe in turns."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "My House", "artist": "Purple Disco Machine", "bpm": 120.0, "seconds": 369}
SWATCHES = {"clay": "#c43b14", "queen": "#fff1b3", "peach": "#ff832e",
            "garden": "#9111ff", "air": "#ffc2a0"}
KNOBS = {"workers": Knob(1., .25, 2.), "chambers": Knob(1., .55, 1.33)}
PADS = {"hatch": Pad("fire", "queen"), "vent": Pad("hold", "peach")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # The two staircases each turn into the ceiling. Split the truss
    # longitudinally, keeping the inner rail free for the air shaft.
    u = np.minimum(abs(x),abs(z))
    d = np.where(cube.posts | cube.corners,1+y,np.where(y>0,3-u,u-1))
    stairs = np.flatnonzero((d>0) & (z>.73))
    wall = np.flatnonzero(cube.posts & (z>0))
    roof = np.flatnonzero(cube.rails & (y>0))
    floor = np.flatnonzero(cube.rails & (y<0))
    along = np.clip((d[stairs]-.15)*3.62,0,9.999)
    cell = along.astype(int)
    return dict(hero=Hero("stab",320,1100), score=Score(), stairs=stairs,
                wall=wall, floor=floor, roof=roof, cell=cell, at=along-cell,
                room=cell+10*(x[stairs]>0), d=d[stairs], left=x[stairs]<0,
                outer=np.where(y[stairs]>.78,y[stairs]>.9,abs(x[stairs])>.9),
                u=u, x=x, z=z, y=y, lane=a.lane.astype('f'), diag=cube.diagonals,
                rear=np.flatnonzero(cube.posts & (z<0)), kick=9., clap=9., fly=9.,
                phase=0., start=0, cycle=0, flash=np.zeros(20,'f'),
                visit=0, stack=0, age=0., side=1, last=0, open=0.)


def lay(rgb,i,tone,light):
    j = np.flatnonzero(light>.012)
    if j.size:
        rgb[i[j]] += tone*light[j,None].astype('f')


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["flash"].fill(0)
        v.update(hero=Hero("stab",320,1100), kick=9., clap=9., fly=9., phase=0.,
                 visit=0, stack=0, start=0, cycle=0, age=0., open=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, open=1., fly=0., stack=10, cycle=0)
        if f.track and f.track.phrase:
            v["cycle"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                              for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
        else:
            v["cycle"] = s.drops
    count = e.beats-v["start"]
    turn = count//8%2
    swap = count//16%2
    act = (s.scene+v["cycle"])%4
    bloom = np.clip((12-s.since)/4,0,1)
    go = max(s.drive,bloom)
    opened = max(bloom, s.storm if s.drops else 0.,float(f.pad["vent"].held))
    v["open"] += (opened-v["open"])*(1-np.exp(-b/.9))
    vent = v["open"]
    v["age"] += b
    v["phase"] += b*(.12+.21*go)*f.knob["workers"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["fly"] = 0. if f.pad["hatch"].pressed else v["fly"]+b
    if e.snap:
        v["side"] *= -1
    if e.beat and count%8==0 and not s.drop:
        v["stack"] = min(10,v["stack"]+1) if s.calm<5 else max(3,v["stack"]-1)
    v["flash"] *= np.exp(-b/.64)
    # Stabs alternate staircases. A brighter chord jumps up more floors.
    if h.note or f.pad["hatch"].pressed or s.drop:
        v["visit"] += 1
        floor = (v["visit"]*(3 if swap else 1)+int(h.pitch*5))%10
        if turn:
            floor = 9-floor
        v["last"] = floor+10*(v["visit"]%2)
        v["flash"][v["last"]] = 1.
        if act==3 or s.drop:
            v["flash"][19-v["last"]] = .87
    # Hollow the clay out from the bottom up. A room has a solid outer
    # wall, a black lintel and a door to the central passage.
    i = v["stairs"]
    room, cell, at = v["room"],v["cell"],v["at"]
    height = min(10,3+v["stack"]+int(2*go))
    grown = cell<height
    hot = v["flash"][room]
    which = ((cell+turn+v["left"]*swap)%3==0) if act!=2 else ((room+turn)%2==0)
    odd = (cell%2)==count%2
    edge = abs(at-.5)
    width = f.knob["chambers"]*(.18+.04*e.rumble+.036*vent)
    walls = v["outer"] | (vent<.48)
    door = (edge<width) & grown & walls
    facing = np.where(odd,.69+.24*e.thump,.44+.31*e.rumble)
    lay(rgb,i,c["clay"],((~grown & (edge<.26) & v["outer"]) | (grown & (edge>.459) & v["outer"]))*walls*(.54-.28*vent))
    lay(rgb,i,c["garden"],door*which*facing)
    lay(rgb,i,c["peach"],door*(~which)*facing*(.68+.26*go))
    # Kick measures out a lungful of air. On the second drop one column
    # inhales as the other exhales. A clap sends it out through a side vent.
    i = v["wall"]
    x,y = v["x"][i],v["y"][i]
    inside = abs(x)<.90
    t = min(1.,v["kick"]*1.13)
    level = -1+2.2*(1-(1-t)**1.7)
    if s.drops and v["cycle"]%2==0:
        level = np.where(x*v["side"]>0,level,-level)
    gap = abs(y-level)
    wind = max(0.,1-v["kick"]*.93)*(.37+.61*go)
    lay(rgb,i,c["peach"],inside*vent*(gap<.61)*(.64+.36*e.rumble))
    lay(rgb,i,c["queen"],(gap<.29+.21*vent)*wind*(.58+.53*vent))
    i = v["rear"]
    shadow = abs(v["y"][i]+.88-1.8*t)
    lay(rgb,i,c["clay"],(shadow<.19)*wind)
    i = v["roof"]
    d,x,z = v["u"][i],v["x"][i],v["z"][i]
    side = (x*v["side"]>0) | (vent>.54)
    fling = abs(d-.83+1.52*v["clap"])
    lay(rgb,i,c["garden"],(fling<.27)*side*(z>-.1)*(.33+.56*go))
    lay(rgb,i,c["air"],(fling<.105)*side*(z>0)*(.34+.56*go))
    # Workers file along the rafters in syncopated little steps.
    scurry = v["phase"]+.047*np.sin(6.28*v["age"]*2)
    trail = d*3.1+scurry+.42*v["lane"][i]
    lay(rgb,i,c["queen"],(abs(trail-np.rint(trail))<.063)*(z>-.15)*(.27+.66*e.air))
    # The queen is always visible. Bands of chitin stretch independently
    # as the abdomen expands. Two lines of eggs spread out from her head.
    i = v["floor"]
    x,z,d = v["x"][i],v["z"][i],v["u"][i]
    centre = .18*np.sin(.39*v["age"])*(-1 if swap else 1)
    length = .29+.24*e.rumble+.105*e.thump
    q = (x-centre)/length
    belly = (abs(q)<1) & (z>.73)
    stripe = np.cos(q*16.2)
    lay(rgb,i,c["clay"],belly*(stripe<-.76)*.52)
    lay(rgb,i,c["queen"],belly*(stripe>=-.23)*(.53+.34*e.rumble))
    lay(rgb,i,c["peach"],(abs(q-1.16)<.11)*(z>.73)*.85)
    eggs = 4*d-.5*scurry
    lay(rgb,i,c["garden"],(abs(eggs-np.rint(eggs))<.128)*((z<.7) & (z>-.08))*(.25+.61*e.rumble))
    if bloom>.01:
        lay(rgb,i,c["peach"],(z>.1)*(abs(q)>1)*bloom*.75)
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))
    # A new brood breaks out of its room. The stair runners cut across
    # corners on the diagonal struts, leaving the other rods dark.
    i = v["stairs"]
    walk = 1.68*v["d"]+np.where(v["left"],scurry,-scurry)
    worker = (abs(walk-np.rint(walk))<.048) & ((~f.cube.corners[i]) | v["diag"][i])
    hatch = abs(v["d"]-1.29*v["fly"])<.32
    lay(rgb,i,c["air"],worker*(.38+.55*e.air)*s.hero_light)
    lay(rgb,i,c["queen"],(edge<.423)*hot*1.27*s.hero_light)
    lay(rgb,i,c["peach"],hatch*.94*s.hero_light)
    lay(rgb,i,c["queen"],hatch*(~v["outer"])*.88*s.hero_light)
    rgb *= min(1.,.18+3.2*f.energy)
