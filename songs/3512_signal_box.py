"""I Operate. Eight short lever handles rock between the two rows of the desk.
An order runs up the telegraph and one beat later its lamp answers overhead.
The operator holds the train at red through the breakdown. All eight go over
at once for the green, then a black express with lit compartment windows
rushes through the signals. Next time the two lines run against each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Operate", "artist": "Billy Kenny & Abby Jane", "bpm": 123.0, "seconds": 316}
SWATCHES = {"stop":"#ff130b", "points":"#1145ff", "distant":"#ffcd0a",
            "clear":"#00fa54", "glass":"#fff6cb"}
KNOBS = {"Throw": Knob(1.,.32,1.38), "Express": Knob(1.,.45,1.75)}
PADS = {"Lever": Pad("fire","distant"), "All clear": Pad("fire","clear")}


def setup(cube):
    x,y,z = cube.xyz.T
    ax = abs(x)
    desk = cube.rails & (ax<1.01) & (z>.95)
    # The ends of the rail are the inside faces of the two corner boxes.
    lo, hi = [np.flatnonzero(desk & (sign*y>0)) for sign in (-1,1)]
    cells = []
    for i in (lo,hi):
        u = np.clip(4*(x[i]+1),0,7.999)
        cells.append((i,u.astype(int),u%1-.5,(abs(y[i])>1.15)))
    poles = np.flatnonzero(cube.posts & (z>0))
    lines = np.flatnonzero((ax>.95) & (abs(z)<1.01) & cube.rails)
    signal = np.flatnonzero(cube.corners & (z>0))
    # Parallel tracks from the rear, around the front pillars, into the roof.
    rail = np.concatenate((poles,lines))
    along = np.where(cube.posts,3+y,np.where(y<0,z+1,5-z))
    return dict(hero=Hero("stab",310,1420), score=Score(), cells=cells,
                poles=poles, lines=lines, rail=rail, along=along[rail], signal=signal,
                x=x,y=y,z=z, cross=cube.diagonals[signal], top=y[signal]>0,
                bank=(x[signal]>0), outside=z[signal]>1.15, hand=0,
                lever=np.zeros(8), pos=np.zeros(8), struck=np.zeros(8), lamp=np.zeros(8),
                queue=[], start=0, dispatch=99., kick=9., snap=9., flip=False, run=0.,
                bass=0., piston=0., low=0., n=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",310,1420), queue=[], dispatch=99., start=0,
                 kick=9., snap=9., run=0., piston=0., bass=0., low=0., n=0)
        for a in ("lever","pos","struck","lamp"):
            v[a].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        v["start"] = e.beats
        if f.track and f.track.phrase:
            v["n"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                         for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12)
        else:
            v["n"] += 1
    n = e.beats-v["start"]
    swap, both, scene = n//8%2, n//16%2, n//32%4
    second = v["n"]>0 and v["n"]%2==0
    v["dispatch"] += db
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["snap"] = 0. if e.snap else v["snap"]+db
    if e.snap:
        v["flip"] = not v["flip"]
    v["struck"] *= np.exp(-db/.43)
    v["lamp"] *= np.exp(-db/.92)
    if s.drop or f.pad["All clear"].pressed:
        v.update(dispatch=0., queue=[], run=0.)
        v["lever"][:] = 1-v["lever"]
        v["struck"][:] = 1
    age = v["dispatch"]
    green = min(1.,max(0.,(10-age)/2))
    train = max(green,s.storm if s.drops and s.drive>.45 else 0.)
    go = max(s.drive,green)
    on = min(1.,.18+3*f.energy)
    if (h.note and age>.65) or f.pad["Lever"].pressed:
        # The yellow distant signal is always the last one in a bank.
        v["hand"] = (v["hand"]+(1,3,5,7)[scene])%8
        j = (0,5,2,6,1,4,7,3)[v["hand"]] ^ (7*swap)
        v["lever"][j] = 1-v["lever"][j]
        v["struck"][j] = 1.
        v["queue"].append((1.,j))
    v["queue"] = [(delay-db,j) for delay,j in v["queue"]]
    while v["queue"] and v["queue"][0][0]<=0:
        _, j = v["queue"].pop(0)
        v["lamp"][j] = 1.
    v["pos"] += (v["lever"]-v["pos"])*(1-np.exp(-db/.104))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.11))
    low = v["low"]
    if low>.37 and not v["bass"]:
        v["piston"] += .5 if both else .25
        v["bass"] = 1.
    elif low<.31:
        v["bass"] = 0.
    v["run"] += db*f.knob["Express"]*(1.1+.5*low+.49*e.thump+.23*scene)

    # The interlocking rods go in on the kick, the release goes the other
    # way on the clap. A separate pair of notched racks take the sub.
    i = v["poles"]
    a = (v["y"][i]+1)*.5
    right = v["x"][i]>0
    if both:
        a = np.where(right,1-a,a)
    k,r = v["kick"],v["snap"]
    bar = abs(a-min(.95,1.32*k))
    catch = abs(a-1+min(.95,1.62*r))
    drive = (.18+.82*go)*(1-.99*train)
    rods = c["stop"]*((bar<.24)*max(0.,1-k)*drive*1.38)[:,None]
    rods += c["points"]*((catch<.26)*max(0.,1-r)*drive*1.47)[:,None]
    for delay,j in v["queue"]:
        wire = (abs(a-1+delay)<.104)&(right==(j>=4))
        rods += c["glass"]*(wire*(1-.46*train)*.93)[:,None]
    rgb[i] = rods
    i = v["lines"]
    q = v["z"][i]*(1.46 if not swap else 2.17)+v["piston"]+.47*low
    teeth = abs(q-np.rint(q))<.10+.16*low
    rgb[i] += c["points"]*(teeth*drive*(.44+.67*low))[:,None]

    # The gaps between pairs of windows are the long black carriages.
    # One locomotive pulls both strings, then a second leaves the far end.
    if train>.08:
        i = v["rail"]
        b = v["along"]
        opposite = (v["x"][i]>0) & (second ^ bool(both))
        path = np.where(opposite,6-b,b)
        speed = v["run"]
        if swap:
            path = 6-path
        gap = speed-path+2.28
        if scene==2:
            gap += .55*(v["x"][i]>0)
        size = 1.59 if scene%2==0 else 1.17
        car = gap/size
        u = car-np.floor(car)
        lit = ((u>.08)&(u<.27))|((u>.35)&(u<.54))
        head = (gap%9.6<.4)
        front = np.where(v["z"][i]>0,1.,.57)
        windows = c["distant"]*(lit*front*train*(.54+.46*e.thump))[:,None]
        windows += c["glass"]*(head*front*train*1.2)[:,None]
        rgb[i] += windows + c["points"]*((u>.69)*(u<.79)*train*front*(.36+.68*low))[:,None]

        # Bright blue wheel strikes under the windows. The clap closes
        # a red shutter across the leading half of one train.
        i = v["poles"]
        wheels = (bar<.19)*max(0.,1-1.52*k)*train
        shutter = (catch<.28)*(right==v["flip"])*max(0.,1-1.24*r)*train
        rgb[i] = rgb[i]*(1-np.maximum(wheels,shutter))[:,None]
        rgb[i] += c["points"]*wheels[:,None] + c["stop"]*shutter[:,None]

    # Red stop boards, the moving switch blades and the green route.
    i = v["signal"]
    upper, cross = v["top"],v["cross"]
    side = v["bank"] == (v["flip"] ^ bool(swap))
    hat = min(1.,3.4*e.air)*max(0.,1-5*abs(f.audio.beat-.5))
    stop = upper & (side | (v["outside"] & (go>.45))) & ~cross
    signals = c["stop"]*(stop*(1-green)*(.31+.72*e.crack))[:,None]
    blink = cross & upper & ~side
    signals += c["glass"]*(blink*hat*.95)[:,None]
    switch = ~upper & (cross if swap else ~cross)
    signals += c["points"]*(switch*(.24+.74*low)*(.36+.64*go))[:,None]
    signals += c["stop"]*((~upper & ~switch)*e.thump*go)[:,None]
    rgb[i] = signals + c["clear"]*((upper & (cross | v["outside"]))*green*.91)[:,None]
    rgb *= s.light*(.2+.8*min(1.,max(0.,s.togo/8)))

    # Bank of eight. Each handle moves across its own short slot, foreground
    # row to background row. The roof repeats the order one beat later.
    colours = np.array([c[k] for k in ("stop","points","stop","distant",
                                       "points","stop","points","stop")])
    i,j,x,row = v["cells"][0]
    pos, hit = v["pos"][j],v["struck"][j]
    handle = abs(x-(pos-.5)*.44*f.knob["Throw"])
    grip = (handle<.18+.19*hit)*(.09+.34*(row==(pos>.5))+.84*hit)
    rgb[i] += colours[j]*(grip*s.hero_light)[:,None]
    rgb[i] += c["glass"]*((handle<.21)*hit*1.48*s.hero_light)[:,None]
    i,j,x,row = v["cells"][1]
    lamp = v["lamp"][j]
    power = (abs(x)<.11+.22*np.maximum(lamp,green))*(.064+1.24*lamp+.91*green)
    rgb[i] += (colours[j]*(1-green)+c["clear"]*green)*(power*s.hero_light)[:,None]
    rgb *= on
