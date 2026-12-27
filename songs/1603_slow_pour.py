"""Codeine. A plum thread hangs from the front left, with a bright swelling for each
syllable. It piles up like treacle wound round a spoon. In the break the pool goes grey
and the last beads take forever to fall. The first drop flings the pour across the roof
in slack loops. The second catches it on the ceiling and pours upwards from both feet.
Bass lifts the coils, kicks buckle them and snares flick a strand back across the lip."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "01. Kasra & Catching Cairo - Codeine", "artist": "", "bpm": 174.0, "seconds": 253}
SWATCHES = {"plum":"#7400ed", "wine":"#d007af", "lilac":"#bb57ff",
            "drowse":"#806687", "bead":"#ffe0ff"}
KNOBS = {"viscosity": Knob(1., .45, 2.), "slack": Knob(1., .4, 1.6)}
PADS = {"pour": Pad("fire","bead"), "invert": Pad("toggle","wine")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.rails)
    k = np.flatnonzero(cube.corners)
    # Unwrap the three visible strands round the cross section of each truss.
    winding = np.arctan2(abs(z[i])-1.15, abs(x[i])-1.15)/(2*np.pi)
    return dict(score=Score(), hero=Hero("voice",285,1060), posts=i, rails=j, joints=k,
                down=(1-y[i])*.5, twist=winding, outer=(abs(x[i])>1.2)&(z[i]>1.2),
                left=x[i]<0, front=z[i]>0, u=np.where(abs(x[j])<1.01,x[j],z[j]),
                cross=abs(x[j])<1.01, near=z[j]>1, roof=y[j]>0, underside=abs(y[j])<1.15,
                side=x[j]>0, top=y[k]>0, face=z[k]>0, west=x[k]<0, lace=cube.diagonals[k],
                t=0., kick=9., flick=9., hand=False, beads=[], flow=0., pool=0., count=0, second=False)


def line(rgb, tone, value):
    v = value.astype(np.float32,copy=False)
    for a in range(3):
        rgb[:,a] += v*tone[a]


def render(f,rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,1060),kick=9.,flick=9.,beads=[],pool=0.,flow=0.,second=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        second = s.drops%2 == 0
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            second = sum(p.kind=="chorus" and (not n or phrases[n-1].kind!="chorus")
                         for n,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.15*s.span) >= 2
        v.update(second=second, count=e.beats, flow=0., beads=[])
    wide = np.clip((12-s.since)/3,0,1)
    go = max(wide,s.drive)
    flood = max(wide,s.storm*go)
    flipped = (v["second"] and s.storm>.55) != f.pad["invert"].active
    n = e.beats-v["count"]
    act = s.scene%4
    left = (n//16%2==0) if flood>.48 else not bool(s.drops)
    v["t"] += dt
    v["kick"] = 0 if e.kick or s.drop else v["kick"]+dt
    v["flick"] = 0 if e.snap or s.drop else v["flick"]+dt
    if e.snap:
        v["hand"] = not v["hand"]
    v["pool"] += (e.rumble-v["pool"])*(1-np.exp(-dt/.24))
    low = v["pool"]
    v["flow"] += dt*(.041+.13*go+.17*low*go)/f.knob["viscosity"]
    t,flow = v["t"],v["flow"]
    slump = .5+.5*np.sin(t*np.pi/8)
    hit = np.exp(-v["kick"]/.48)
    wind = min(1.,max(0.,s.togo/8))
    sleepy = max(1-go,1-wind)
    ink = c["plum"]*(1-.75*sleepy)+c["drowse"]*.75*sleepy
    # The thread winds onto itself at the foot. Change its handedness every
    # eight, compress each turn against the previous one on a kick.
    i = v["posts"]
    post = np.zeros((i.size,3),np.float32)
    y = 1-v["down"] if flipped else v["down"]
    home = v["left"]==left
    front = v["front"]
    thread = v["outer"] & (home | (flipped and flood>.56))
    high = .20+.21*slump+.41*low*go+.13*flood
    height = high + .10*np.where(home,1.,-1.)*np.sin(t*1.57)
    twist = v["twist"]*(1 if n//8%2 else -1)
    tilt = np.where(home,1,-1) if act in (1,3) else 1
    turns = (2.6+1.1*(act==2)+1.7*hit*go)*(1-y)+twist*tilt+flow
    wrap = abs(turns-np.rint(turns))
    heap = np.clip((height-1+y)*18,0,1)*(wrap<.173)
    weight = np.where(front,np.where(home,1.,.37+.63*go),.41*go*(home if n//8%2 else ~home))
    if wide:
        height_wave = np.cos(np.pi*s.since/2)
        heap *= np.where((y if flipped else 1-y) < .5+.32*height_wave, 1., .28)
    line(post,ink,heap*weight*(.70+.3*low))
    line(post,c["wine"],heap*(wrap<.082)*weight*(.58+.4*hit))
    line(post,c["lilac"],thread*(.42+.28*h.level+.14*flood))
    # Impact squeezes the stack, expelling one fat turn up each post.
    d = 1-y-.07-1.12*v["kick"]+.24*twist
    line(post,c["wine"],(abs(d)<.154)*go*weight)
    line(post,c["lilac"],(abs(d)<.071)*go*weight*.74)

    # Each hanging loop touches the high rod at the two shoulders and
    # the low rod across its belly. The longer the span the deeper the sag.
    j = v["rails"]
    rail = np.zeros((j.size,3),np.float32)
    roof = v["roof"] != flipped
    u = v["u"]
    bend = (u if act!=2 else abs(u)) * (1.05+.44*(act==1 or act==3))
    bend += (flow if n//16%2 else -flow)*np.where(roof,1.,-.62)
    if wide:
        # Whip the bight out from the spout, first one great arc then a double fold.
        bend = (1-wide)*bend + wide*((abs(u) if flipped else u)*(.84 if flipped else .57)
                + .35*np.cos(s.since*np.pi/2) + .20*roof)
    bend += .22*np.sin(t*.8)*v["side"]*(~v["cross"])
    sag = .5+.5*np.cos(6.283*bend)
    slack = (.18+.20*low+.10*hit)*f.knob["slack"]
    loop = np.where(v["underside"]!=flipped,sag,1-sag)
    lip = np.clip((loop+slack-.99)*13,0,1)
    extent = np.where(v["near"],1.,np.where(v["cross"],.08*flood,.72*go*((v["side"]==left) | (wide>.2))))
    draw = np.where(roof,.18+.65*go,.54+.36*low)
    line(rail,ink,lip*extent*draw)
    line(rail,c["wine"],(loop>.934)*extent*(.42+.41*low)*np.where(roof,go,1.))
    # Long snap of the loose end, from alternate hands, splitting on the return.
    swipe = (u if v["hand"] else -u) if not flipped else 2*abs(u)-1
    lash = abs(swipe+.92-2.42*v["flick"]+.22*v["underside"])
    line(rail,c["lilac"],(lash<.44)*roof*extent*go*.95)
    line(rail,c["bead"],(lash<.10)*roof*extent*go*.64)
    if wide:
        line(rail,c["lilac"],lip*extent*wide*.42)
    k = v["joints"]
    joint = np.zeros((k.size,3),np.float32)
    source = v["top"]!=flipped
    main = v["west"]==left
    pool = (~source)&(main | (go>.5))
    line(joint,ink,pool*np.where(v["face"],.55+.43*low,.22*go*v["lace"])*np.where(v["lace"],1.,.29))
    line(joint,c["wine"],source*v["face"]*(main | (flood>.56))*(~v["lace"])*(.38+.57*e.crack))
    line(joint,c["lilac"],v["lace"]*v["face"]*((.68*wide+.47*go*hit)*(~source)))
    dim = s.light*(.22+.78*wind)*(1-.20*h.shine)*(1+.24*wide)

    post *= dim
    rail *= dim
    joint *= dim
    # A swelling runs faster than the strand itself. It stretches as it
    # falls, then spreads across the crossed strands of the receiving cup.
    if h.note or s.drop or f.pad["pour"].pressed:
        v["beads"] = v["beads"][-2:]+[[0.,left,h.pitch,s.drop or f.pad["pour"].pressed or (flood>.6 and n//8%2)]]
    for bead in v["beads"]:
        bead[0] += dt*(.23+.46*go+.24*bead[2])/f.knob["viscosity"]
        a,side,pitch,both = bead
        gap = y-(.32*a+.68*a*a)
        on = front & ((v["left"]==side) | both)
        body = np.clip((.074+.043*a-abs(gap))*36,0,1)*on
        line(post,c["bead"],body*s.hero_light*(.60+.27*h.level))
        line(post,c["wine"],(gap<-.12)*(gap>-.24)*on*s.hero_light*.55)
        catch = max(0,1-abs(a-1)/.23)
        line(joint,c["lilac"],(~source)*v["face"]*((v["west"]==side)|both)*v["lace"]*catch*s.hero_light)
    v["beads"] = [b for b in v["beads"] if b[0]<1.25]
    rgb[i],rgb[j],rgb[k] = post,rail,joint
    rgb *= .34+.66*min(1.,3.5*f.energy)
