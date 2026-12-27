"""Etherwood floods the All Night brick game. A pearl ball floats between
the bat and a wall of violet glass. High notes pick out bricks by pitch,
each snare punches one through and the tide seeps into the empty cells.
At the drop the water breaks over the wall and the reflection comes
alive as a second player. Next time the bats turn onto the two posts
and the balls skim sideways through a standing wave."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "All Night [Etherwood Remix]", "artist": "Camo & Krooked",
        "bpm": 175.0, "seconds": 364}
SWATCHES = {"glass": "#7521eb", "tide": "#00c398", "pearl": "#edfff8",
            "bat": "#f0ac23", "deep": "#126790"}
KNOBS = {"spin": Knob(1,.4,1.8), "paddle": Knob(1,.5,1.65)}
PADS = {"multiball": Pad("hold","pearl"), "smash": Pad("fire","bat")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    post = cube.posts
    cross = cube.rails & (abs(z)>1.01)
    # Playfield edges run between the corner boxes, one unit each way.
    front = np.flatnonzero((post | cross) & (z>0))
    echo = np.flatnonzero((post | cross) & (z<0))
    links = np.flatnonzero(cube.rails & ~cross)
    u = np.where(post,y,x)
    edge = np.where(post,np.where(x<0,0,2),np.where(y>0,1,3))
    spot = np.clip(4*(1+u),0,7.999)
    brick = 8*edge+spot.astype(int)
    return dict(lead=Hero("lead",610,1130), score=Score(), x=x,y=y,z=z,
                face=front, echo=echo, links=links, corner=np.flatnonzero(cube.corners & (z>0)),
                u=u, edge=edge, brick=brick, tile=abs(spot%1-.5)<.303,
                wall=np.ones(32,bool), hit=np.zeros(32,np.float32),
                run=0., time=0., serve=0., kick=9., snap=9., note=9.,
                bat=0., aim=0., side=0, start=0, act=0, level=-1, rip=9., strike=0.)


def put(rgb, i, tone, a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += tone*a[j,None]


def reflect(t):
    return 1-2*abs(t%2-1)


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",610,1130), run=0.,time=0.,serve=0.,kick=9.,snap=9.,
                 note=9.,bat=0.,aim=0.,side=0,start=0,act=0,level=-1,rip=9.,strike=0.)
        v["hit"].fill(0)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats,act=s.drops,level=-1,run=0.,rip=0.)
        if f.track and f.track.phrase:
            # Score may anticipate the incoming phrase by a fraction of a beat.
            v["act"] = 1 + int(any(p.kind=="chorus" and p.end is not None
                                    and p.end < (f.track.elapsed or 0)-8*s.span
                                    for p in f.track.phrases))
    n = e.beats-v["start"]
    flood = min(1.,max(0.,(12-s.since)/3))
    go = max(flood,s.drive)
    playing = s.drops and go>.42
    sideways = bool(playing) and ((v["act"]%2==0) != (s.scene%3==2))
    bat, ceiling = (0,2) if sideways else (3,1)
    left, right = (3,1) if sideways else (0,2)
    extra = playing or f.pad["multiball"].held
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["rip"] = 0. if f.pad["smash"].pressed else v["rip"]+b
    v["note"] += b
    v["hit"] *= np.exp(-b/.61)
    if h.note:
        v.update(note=0.,side=1-v["side"],aim=1.78*h.pitch-.89)
    # A drum collision fixes the vertical phase. Between hits the ball
    # coasts, losing speed at the top of its arc in the quiet sections.
    v["serve"] += b*(.39+.61*go)
    if e.kick or s.drop:
        v["serve"] = 0.
    elif e.snap:
        v["serve"] = 1.
    v["run"] += b*(.21+.43*go+.18*e.rumble)*f.knob["spin"]
    bx = .87*reflect(v["run"])+.1*v["aim"]
    by = reflect(v["serve"])
    by = .95*(by+.36*(1-go)*(1-by*by))
    v["bat"] += (bx-v["bat"])*(1-np.exp(-b/.19))
    wall, hit = v["wall"], v["hit"]
    if v["level"]!=(n//16,bat) or wall.sum()<6:
        v["level"] = (n//16,bat)
        wall[:] = True
        wall[8*bat:8*bat+8] = False
        if extra:
            wall[ceiling*8+2:ceiling*8+6] = False
        # Each level starts with a different tunnel through the glass.
        for side in (left,right):
            gap = (n//16+side*2)%7
            wall[side*8+gap:side*8+gap+2] = False

    def break_glass(edge, pos, radius):
        index = int(np.clip(4*(1+pos),0,7))
        sl = slice(edge*8+max(0,index-radius),edge*8+min(8,index+radius+1))
        wall[sl], hit[sl] = False, 1.

    if h.note:
        break_glass((left,right)[v["side"]],v["aim"],0)
    if e.snap or f.pad["smash"].pressed:
        v["strike"] = bx
        break_glass(ceiling,bx,1 if go>.5 else 0)
    if s.drop or f.pad["smash"].pressed:
        for side in (left,right):
            break_glass(side,0.,2)

    # Violet brick faces with green water left in the holes. Back wall
    # only reflects alternate rows of unbroken bricks.
    i = v["face"]
    edge,u,brick = v["edge"][i],v["u"][i],v["brick"][i]
    side = (edge==left)|(edge==right)
    tile = v["tile"][i]
    water = .38*np.sin(1.2*v["time"]+edge*1.57)+.56*e.rumble-.17
    under = (u<water) & side
    intact = tile*wall[brick]
    put(rgb,i,c["glass"],intact*(.52+.3*go)*(~under))
    put(rgb,i,c["tide"],intact*under*(.46+.52*e.rumble))
    put(rgb,i,c["deep"],tile*(~wall[brick])*side*(.4+.44*go))
    put(rgb,i,c["pearl"],tile*hit[brick]*(.46+.24*go))
    j = v["echo"]
    put(rgb,j,c["glass"],v["tile"][j]*wall[v["brick"][j]]*((v["brick"][j]+n//8)%2==0)*(.26+.24*go))
    # The bat stretches with the sub. A kick sends its two ends skating
    # apart. The returning bat is steered by the opposite player's shot.
    width = (.19+.27*e.rumble+.18*e.thump)*f.knob["paddle"]
    gap = abs(u-v["bat"])
    put(rgb,i,c["bat"],(edge==bat)*(gap<width)*(.72+.32*e.thump))
    put(rgb,i,c["tide"],(edge==bat)*(abs(gap-width-.14)<.09)*go)
    if extra:
        put(rgb,i,c["bat"],(edge==ceiling)*(abs(u+bx)<width)*.88)
    k = v["kick"]
    put(rgb,i,c["tide"],side*(abs(u+1-1.55*k)<.28)*go*max(0.,1.15-k))
    j = v["links"]
    z = v["z"][j]
    below = (v["x"][j]<0 if sideways else v["y"][j]<0)
    r = v["snap"]
    wake = np.where(below,k,r)
    lanes = np.clip((.33+.25*e.rumble-abs(z-1+2.5*wake))*12,0,1)
    put(rgb,j,c["tide"],lanes*(.25+.75*go))
    put(rgb,j,c["bat"],(~below)*lanes*(v["strike"]*v["x"][j]>0)*go)
    # Whitecaps break over the corner that the ball is moving towards.
    j = v["corner"]
    horiz,vert = (v["y"][j],v["x"][j]) if sideways else (v["x"][j],v["y"][j])
    pair = (horiz*bx>0)
    collision = np.where(vert>0,e.crack,e.thump)
    put(rgb,j,c["tide"], ((pair & f.cube.diagonals[j]) | ((collision>.55) & pair))*(.38+.58*collision)*(.51+.49*go))
    if v["rip"]<3:
        ring = abs(u-reflect(v["rip"]*1.24))
        put(rgb,i,c["tide"],side*(ring<.48)*.85)
    rgb *= s.light*(.24+.76*min(1.,s.togo/8))*(1-.28*h.shine)
    # One ball projected onto all four edges. Its second reflection
    # steps out of the water on the drop. The third skips on the surface.
    light = np.zeros_like(u)
    balls = [(bx,by,.123,1.)]
    if extra:
        balls.append((-bx,-by,.095,.84))
        if n//8%2==0 or f.pad["multiball"].held:
            balls.append((reflect(1.5*v["run"]+.4),.4*np.sin(v["time"]*3),.084,.68))
    for x,y,size,gain in balls:
        d = abs(u-np.where(side,y,x))
        core = np.clip((size-d)*35+.5,0,1)
        light = np.maximum(light,core*gain)
    note = (edge==(left,right)[v["side"]])*(abs(u-v["aim"])<.17)
    light = np.maximum(light,note*max(h.level,np.exp(-v["note"]/.42)))
    rgb[i] *= (1-.85*light[:,None])
    put(rgb,i,c["pearl"],light*s.hero_light)
    rgb *= min(1.,.32+4*f.energy)*(.86+.32*flood)
