"""Like You. A stylus skims a brass key above a blank. Each vocal attack
cuts a tooth, then a second wheel repeats the cut below, throwing filings.
The kick and clap drive opposing banks of lock pins. In the break the
two keys hang alone. On the drop the pins line up and the door opens
on rose light, first on the left hinge, then right, double and overhead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Like You", "artist": "Hot Since 82", "bpm": 123.0, "seconds": 438}
SWATCHES = {"brass": "#e58b16", "wheel": "#fff69e", "rose": "#ff0042", "edge": "#ff928d", "iron": "#ac1231"}
KNOBS = {"bite": Knob(1., .5, 1.6), "delay": Knob(.53, .12, 1.3)}
PADS = {"cut": Pad("fire", "wheel"), "unlock": Pad("fire", "rose")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Across the truss the strips act as four different cutting depths.
    layouts = []
    for upright in (False, True):
        u,v = (y,x) if upright else (x,y)
        key = np.flatnonzero((cube.posts if upright else cube.rails & (abs(x)<.8)) & (z>.78))
        pin = np.flatnonzero((cube.rails & (abs(x)<.8) if upright else cube.posts) & (z>.78))
        rank = (abs(v[key])>.91).astype(int)*2+(z[key]>.91)
        layouts.append((key, u[key], v[key]>0, rank, pin, v[pin], u[pin]>0))
    side = np.flatnonzero(cube.rails & (abs(z)<.78))
    trim = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(), voice=Hero("voice", 330, 795), layouts=layouts,
                side=side, depth=z[side], top=y[side]>0, right=x[side]>0,
                trim=trim, cross=cube.diagonals[trim], cx=x[trim], cy=y[trim],
                seed=cube.rng.random(cube.n).astype(np.float32),
                teeth=np.array([[2,1,3,2,3,1,2],[2,1,3,2,3,1,2]]),
                queue=[], wheel=np.array([0,0]), age=np.array([9.,9.]),
                step=0, tick=0., punch=9., slap=9., open_age=99., start=0, low=0., direction=1, chorus=0)


def light(rgb, i, colour, a):
    j = np.flatnonzero(a>.005)
    rgb[i[j]] += colour*a[j,None]


def render(f, rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(voice=Hero("voice",330,795), step=0, tick=0., punch=9., slap=9.,
                 open_age=99., start=0, low=0., direction=1, chorus=0)
        w["queue"].clear()
        w["age"][:] = 9.
        w["teeth"][1] = w["teeth"][0]
    h = w["voice"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    w["tick"] += b
    w["open_age"] += b
    if s.drop:
        w["chorus"] = s.drops
        if f.track and f.track.phrases:
            # Count transitions, as a chorus can span several deck phrases.
            phrases = f.track.phrases
            w["chorus"] = max(s.drops, sum(
                q.kind=="chorus" and (not m or phrases[m-1].kind!="chorus")
                for m,q in enumerate(phrases) if q.time <= (f.track.elapsed or 0)+.2*s.span))
    if s.drop or f.pad["unlock"].pressed:
        w.update(open_age=0., start=e.beats)
        w["direction"] *= -1
    n = e.beats-w["start"]
    t, door = w["tick"], w["open_age"]
    opened = max(0.,min(1.,(11-door)/3))
    drive = max(s.drive,opened)
    act = (s.scene+s.drops)%4
    hinge = (w["chorus"]-1)%4
    upright = (door<8 and hinge==3) or (door>=8 and act==2 and drive>.48)
    i,x,old,rank,p,y,right = w["layouts"][int(upright)]
    w["punch"] = 0. if e.kick or s.drop else w["punch"]+b
    w["slap"] = 0. if e.snap else w["slap"]+b
    k,a = w["punch"],w["slap"]
    w["low"] += (min(1.,e.rumble)-w["low"])*(1-np.exp(-b/.14))
    low = w["low"]
    # Make a physical copy of the last cut, including pitch, even if
    # another syllable arrives before the wheel has caught up.
    w["age"] += b
    if h.note or f.pad["cut"].pressed:
        w["step"] += 1
        j = 6-abs(6-w["step"]%12)
        depth = min(3, 1+int(h.pitch*3))
        if depth == w["teeth"][0,j]:
            depth = 1+depth%3
        w["teeth"][0,j] = depth
        w["wheel"][0],w["age"][0] = j,0.
        w["queue"].append((t+f.knob["delay"],j,depth))
    while w["queue"] and t>=w["queue"][0][0]:
        _,j,depth = w["queue"].pop(0)
        w["teeth"][1,j] = depth
        w["wheel"][1],w["age"][1] = j,0.

    # Front tumblers. The two banks never occupy the same slot until release.
    off = np.where(right,1.,-1.)
    if n//8%2:
        off = -off
    press = np.exp(-k/.42)
    snap = np.exp(-a/.32)
    gap = y*off if act in (0,3) else y
    bottom = -.63+.69*press+.27*low
    upper = .64-.65*snap-.18*low
    pin = (abs(gap-bottom)<.21+.1*low)
    bolt = (abs(gap-upper)<.18+.13*snap)
    intro = bool(f.track and f.track.phrase and f.track.phrase.kind=="intro")
    power = (.18+.82*drive)*(.4 if intro else 1.)
    if intro:
        bolt &= right
        pin &= ~right
    light(rgb,p,c["rose"],pin*power*(.64+.5*press))
    light(rgb,p,c["edge"],bolt*power*(.35+.63*snap))
    if opened:
        # The hinge holds as a solid bar. The free edge splits at the lock.
        fixed = right == (hinge in (1,3))
        if hinge==2:
            fixed = abs(y)>.54
        slit = .13+.57*abs(np.sin(.78*door))
        light(rgb,p,c["rose"],(fixed | (abs(y)>slit))*opened*.84)
        light(rgb,p,c["edge"],(abs(abs(y)-slit)<.10)*opened*.8)

    # The bass moves the lock barrel through the depth of the cube.
    j,d,roof = w["side"],w["depth"],w["top"]
    z = d*np.where(roof,1.,-1.) if n//16%2 else d
    piston = -.59+.92*low+.27*np.sin(t*1.57)
    ridge = abs(z-piston)
    light(rgb,j,c["iron"],(ridge<.17+.13*low)*power*(.65+.55*low))
    hat = min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.5)*5)
    light(rgb,j,c["wheel"],(abs(z+piston)<.16)*hat*roof)
    if opened:
        free = (w["right"] != (hinge==1)) if hinge<2 else (roof if hinge==3 else True)
        swing = .78*np.cos(door*np.pi/2)
        light(rgb,j,c["rose"],(abs(d-swing)<.46)*free*opened)
    trim = w["trim"]
    latch = (w["cx"]*w["cy"]>0) == bool(n//2%2)
    light(rgb,trim,c["rose"],w["cross"]*latch*(.24+.66*drive)*(.58+.42*low))
    light(rgb,trim,c["edge"],(~w["cross"])*opened*(.44+.48*press))
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))

    # The paired blanks roll over to expose their opposite faces.
    roll = w["direction"]*(-1 if n//16%2 else 1)
    pos = np.clip((roll*x+.8)*4.375,0,6.999)
    cell = pos.astype(int)
    part = abs(pos-cell-.5)
    copy = (~old).astype(int)
    tooth = w["teeth"][copy,cell]
    lane = rank if roll>0 else 3-rank
    cut = (part < .49-.096*tooth*f.knob["bite"]) & (lane>=tooth-1)
    spine = (lane==3) & (part<.32)
    if door<8:
        spread = abs(x) if hinge==2 else (x*(1 if hinge==1 else -1)+.8)*.5
        opening = .8*abs(np.sin(door*np.pi/4))
        light(rgb,i,c["rose"],(spread<opening)*(.58+.39*low)*s.hero_light)
        cut &= spread>=opening
    head = w["wheel"][copy]
    age = w["age"][copy]
    idle = age>2
    guide = 3+2.86*np.sin(t*.63-.37*copy)
    at = np.where(idle,guide,head)
    dx = abs(pos-at-.5)
    shimmer = np.exp(-age/.42)
    gain = (.38+.36*drive+.18*opened)*s.hero_light
    blank = (cut | spine) & (dx>.58)
    light(rgb,i,c["brass"],blank*gain*np.where(old,1.,.84))
    light(rgb,i,c["wheel"],(dx<.31+.23*shimmer)*(.58+.57*shimmer)*s.hero_light)
    chips = (abs(dx-.36-1.45*age)<.42) & (w["seed"][i]>.53)
    light(rgb,i,c["wheel"],chips*shimmer*s.hero_light)
    # The filing thrown off the copy skips up the nearest jamb.
    dust = w["age"][1]
    if dust<.88:
        fleck = (abs(y+.79-1.92*dust)<.24) & (w["seed"][p]>.57)
        near = right == ((w["wheel"][1]-3)*roll>=0)
        light(rgb,p,c["wheel"],fleck*near*(1-dust)*s.hero_light)
    rgb *= min(1.,.13+3*f.energy)
