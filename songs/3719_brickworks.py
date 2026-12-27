"""Noisia's brickworks. The bass extrudes two tongues of sulphur clay from
violet dies, the snare cuts a course free and each kick beds another one.
The first drop ejects the entire stack. The machine turns on its side for
the next, then works upside down and finally feeds from both ends at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Yellow Brick", "artist": "Noisia", "bpm": 123.0, "seconds": 454}
SWATCHES = {"clay":"#ffbb00", "sulphur":"#ffe500", "die":"#5420ff", "wire":"#fff6b4"}
KNOBS = {"feed": Knob(1.,.45,1.9), "mortar": Knob(.26,.14,.52)}
PADS = {"eject": Pad("fire","sulphur"), "turn": Pad("fire","die")}


def setup(cube):
    # Each of four ways up, separate the two dies, the conveyor across
    # their feet, and the four chutes running away from the audience.
    x,y,z = cube.xyz.astype(np.float32).T/1.3
    axis = np.full(cube.n,-1)
    for path in cube.paths:
        axis[path] = np.ptp(cube.xyz[path],axis=0).argmax()
    span = np.max(y[cube.posts])
    frames = []
    for a,b in ((x,y),(-y,x),(-x,-y),(y,-x)):
        def rail(mask, along, which):
            j = np.flatnonzero(mask & cube.edges)
            return j, np.clip(.5+along[j]*(.5/span),0,1), which[j]>0
        vertical = axis == (1-len(frames)%2)
        across = axis == len(frames)%2
        frames.append((rail((z>0)&vertical,-b,a),
                       rail((z>0)&across,a,b),
                       rail(axis==2,-z,a*b),
                       rail((z<0)&vertical,-b,a)))
    j = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(), hero=Hero("bass",55,275), frames=frames,
                corners=j, cross=cube.diagonals[j], pair=(x[j]*y[j]>0),
                kick=9., snare=9., growl=9., toss=99., start=0, drop=0, turn=0,
                motor=0., pos=0., clock=0., rows=0, knife=False, pitch=.5)


def lay(rgb, j, col, a):
    q = np.flatnonzero(a>.01)
    rgb[j[q]] += a[q,None]*col


def bricks(x, gap):
    return np.abs(x-np.floor(x)-.5)<(.5-.5*gap)


def render(f,rgb):
    v,c,k = f.state,f.colour,f.knob
    if f.discontinuity:
        v.update(hero=Hero("bass",55,275), kick=9., snare=9., growl=9., toss=99.,
                 start=0, drop=0, motor=0., pos=0., clock=0., rows=0, knife=False, pitch=.5)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, drop=s.drops, rows=0, motor=0., pos=0.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    if f.pad["turn"].pressed:
        v["turn"] += 1
    v["toss"] = 0. if s.drop or f.pad["eject"].pressed else v["toss"]+dt
    v["clock"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snare"] = 0. if e.snap else v["snare"]+dt
    if e.snap:
        v["knife"] = not v["knife"]
    if e.kick:
        v["rows"] += 1
    n = e.beats-v["start"]
    flip, oppose = n//8%2, n//16%2
    act = (s.scene+max(0,v["drop"]-1))%4
    turn = (v["turn"]+act)%4
    hot = max(0.,min(1.,(10-v["toss"])*.5))
    go = max(s.drive,hot)
    if s.calm>5 and not hot:
        turn = v["turn"]%4
    dies, belt, chutes, wall = v["frames"][turn]
    gap = k["mortar"]+.06
    # Feed by whole bricks, with the pitch of the grinding bass deciding
    # which die is open. A change of timbre within a growl is a new stroke.
    v["growl"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.14 and v["growl"]>.26) or s.drop:
        v.update(growl=0., pitch=h.pitch)
        v["motor"] += k["feed"]*(1+int(h.pitch>.44))
    v["pos"] += (v["motor"]-v["pos"])*(1-np.exp(-dt/.145))
    feed, pitch = v["pos"], v["pitch"]
    low = min(1.,.62*h.level+.56*e.rumble)
    stroke = max(np.exp(-v["growl"]/.36),.65*h.level)
    kick, snap = v["kick"], v["snare"]
    rows = 5 if act in (0,2) else 4
    # Clay extrudes from the top. The stack grows upwards a course per
    # thud. On release the courses separate and shoot out of the dies.
    j,x,right = dies
    chosen = right == bool((pitch>.27)^bool(flip))
    u = np.where(right & bool(oppose or act==3),1-x,x)
    advance = np.clip(v["toss"]*.64,0,1)
    ram = .065+.16*low+.115*stroke+.12*chosen+.04*hot
    ram += .055*np.sin(v["clock"]*1.6)
    fill = (1+v["rows"]%3)/rows
    floor = 1-fill*(.46+.54*go)-.16*e.thump
    offset = .16*np.exp(-kick*5)*np.cos(kick*14)
    mould = (u<ram-.088)
    lay(rgb,j,c["die"],mould*(.62+.31*go))
    course = bricks((1-u+offset)*rows,gap)
    laid = course & (u>np.maximum(floor,ram+.08))
    if advance<1:
        laid = bricks((u-advance**2)*rows,.22+advance*.32) & (u>ram)
    lay(rgb,j,c["clay"],laid*(.44+.23*go+.12*e.thump))
    # Knife edge through the gap. Leave black on either side of the blade.
    wire = np.abs(u-ram)<.052+.05*stroke
    lay(rgb,j,c["sulphur"],wire*(.56+.29*stroke))
    lay(rgb,j,c["wire"],wire*chosen*stroke*.44)
    falling = ram+.09+min(1.,snap*1.6)**2*(1-ram)
    lay(rgb,j,c["wire"],(abs(u-falling)<.087)*max(0.,1-1.25*snap)*.53)
    # Conveyor advances one pocket each kick, staggered half a course.
    j,x,upper = belt
    step = v["rows"]-np.exp(-kick*6)
    t = np.where(upper,x,1-x) if flip else x
    pocket = t*5-step+.5*upper
    if act in (2,3):
        pocket = abs(x-.5)*6-step+.5*upper
    if not v["drop"] or s.calm>4:
        upper_silent = upper & (hot==0)
    else:
        upper_silent = upper & (flip==1) & (hot==0)
    active = ~upper_silent*np.where(upper,go*.49, .42+.27*go)
    lay(rgb,j,c["clay"],bricks(pocket,gap+.09)*active*(~upper | (hot>.1) | (x<.48)))
    cut = abs(t-(min(1.,snap*1.65) if v["knife"] else 1-min(1.,snap*1.65)))
    lay(rgb,j,c["die"],(cut<.23)*max(0.,1-snap)*.97)
    lay(rgb,j,c["wire"],(cut<.051)*max(0.,1-snap)*.87)
    # Alternating crossed braces lock on the backbeat. Hats pick out
    # the other pair while cut bricks tumble down the two open chutes.
    j = v["corners"]
    pair = v["pair"] == bool((n//2+turn)%2)
    hat = np.clip(1-5*abs(f.audio.beat-.5),0,1)*min(1.,3*e.air)
    lay(rgb,j,c["die"],pair*(.26+.42*go+.3*e.crack)*(v["cross"] | (hot>.4)))
    lay(rgb,j,c["wire"],~pair*v["cross"]*hat*.4)
    j,x,odd = chutes
    send = odd == bool(v["knife"]^bool(oppose))
    moving = bricks(x*3-feed+.5*odd,gap+.19)
    lay(rgb,j,c["sulphur"],moving*send*(x<.61+.39*hot)*go*(.29+.27*low))
    lay(rgb,j,c["die"],(abs(x-min(1.,kick*1.55))<.16)*~send*max(0.,1-kick)*go)
    if go>.35 and (hot or oppose):
        j,x,odd = wall
        block = bricks(x*rows+feed*.5+.5*odd,gap+.16)
        lay(rgb,j,c["die"],block*(x>.67-.36*hot)*go*.66)
    np.minimum(rgb,.86,out=rgb)
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*min(1.,.21+3*f.energy)
