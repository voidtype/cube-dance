"""On Your Side. Two walkers, apricot and slate, take opposite sides of
a Möbius strip. One twist travels up the posts and across the proscenium.
Each lead note makes the two take a step. The kick folds the bottom seam
and a snare ripples the silk. At the drop they meet on the same surface
and dance cheek to cheek. Later they ride the underside, exchange colours
at the twist and finally walk home together along the crown.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "On Your Side", "artist": "Opiuo/Russ Liquid", "bpm": 142.0, "seconds": 248}
SWATCHES = {"apricot": "#ff9a50", "slate": "#426bf0", "stitch": "#ffeeb6", "fold": "#833ebe"}
KNOBS = {"stride": Knob(1., .4, 1.75), "twist": Knob(1., .3, 2.)}
PADS = {"embrace": Pad("hold", "apricot"), "inside out": Pad("toggle", "slate")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    side = cube.rails & (abs(x) > abs(z))
    # Unroll a six-edge belt. Its centreline goes over the audience,
    # down both uprights, out along the feet and across the back.
    arch = ((cube.posts | cube.corners) & (z > 0)) | (cube.rails & ~side & (z>0) & (y>0))
    feet = (y<0) & ((cube.rails & (side | (z<0))) | (cube.corners & (z<0)))
    i = np.flatnonzero(arch | feet)
    dist = np.where(arch, np.where(abs(x)>abs(y),1-y*.5,abs(x)*.5),
                    np.where(abs(x)>abs(z),2-z*.5,3-abs(x)*.5))
    # A strip has several parallel strands. Select the inner and outer
    # threads independently so a half turn can actually exchange them.
    outside = np.where(arch,np.maximum(abs(x),abs(y)),np.maximum(abs(x),abs(z)))
    across = np.where(arch,z,-y)
    angle = np.arctan2(across-.922,outside-.922)
    rail = np.flatnonzero(cube.rails & (y<0) & ~side & (z>0))
    echo = np.flatnonzero((cube.posts & (z<0)) | (side & (y>0)))
    return dict(strip=(i,(dist*np.sign(x))[i], angle[i],arch[i],cube.diagonals[i]),
                rail=(rail,x[rail]), echo=(echo,np.where(y[echo]>.85,1.5+.5*z[echo],.5+.5*y[echo]),
                                          np.sign(x[echo])),
                score=Score(),hero=Hero("lead",315,1050),turn=0.,step=0.,swing=0.,
                punch=9.,snap=9.,note=9.,low=0.,start=0,act=0,pitch=.5,foot=1)


def add(rgb,i,colour,a):
    j = np.flatnonzero(a>.015)
    rgb[i[j]] += a[j,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,1050),turn=0.,step=0.,swing=0.,punch=9.,
                 snap=9.,note=9.,low=0.,start=0,act=0,foot=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,act=s.drops,swing=0.,step=0.,turn=0.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n,act = e.beats-v["start"],v["act"]
    paired = (s.storm>.57 and act>0) or f.pad["embrace"].held
    release = max(0.,min(1.,(10-s.since)*.5))
    go = max(s.drive,release)
    v["punch"] = 0. if e.kick or s.drop else v["punch"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.35):
        v["note"],v["pitch"],v["foot"] = 0.,h.pitch,-v["foot"]
        v["step"] += .21+.28*h.pitch
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.2))
    bass = v["low"]
    spring = v["step"]*(1-np.exp(-b/.17))
    v["step"] -= spring
    motion = 0 if f.freeze else -1 if f.reverse else 1
    v["swing"] += motion*(b*(.10+.24*go)+spring)*f.knob["stride"]
    v["turn"] += motion*b*(.23+.83*bass+.35*go)*f.knob["twist"]*(1-2*(n//16%2))
    t = v["swing"]
    note = max(h.level,np.exp(-v["note"]/.42))
    i,u,lane,front,cross = v["strip"]
    a = abs(u)
    # The long crease propagates along the belt from the clap.
    ripple = np.clip(1-abs(a-1.92*v["snap"])*4,0,1)
    theta = np.pi*u/6 + v["turn"] + .75*ripple + .42*bass*np.sin(4*u-t)
    facing = np.cos(theta-lane)
    if f.pad["inside out"].active:
        facing = -facing
    # The two coloured hems take turns facing the crowd. The bass
    # spreads the twist. Quiet silk has only its narrow outer threads.
    stripe = abs(facing) > (.85-.14*bass-.16*release)
    show = (front | (a<1.55+.42*go+.75*release)) & (~cross | (release>.5))
    # A moving shadow at each bend leaves space around the feet.
    weave = np.cos(5.5*u-v["turn"])
    silk = show*stripe*(weave>-.62-.28*release)*(.34+.13*go)
    warm,cool = c["apricot"],c["slate"]
    if act == 3 and n//8%2:
        warm,cool = cool,warm
    gold = silk*(facing>0)*(.72+.22*release)
    blue = silk*(facing<0)
    violet = ripple*(.41+.21*go)
    # A broad clasp runs along the inverted side with every kick.
    k = v["punch"]
    buckle = abs(a-1.5+.95*k)
    violet += (buckle<.155)*(k<1.32)*go*.61
    idx,x = v["rail"]
    fold = abs(abs(x)-(.78-.72*min(1.,k*1.52)))
    add(rgb,idx,c["slate"],(fold<.21)*(k<.91)*(.27+.65*go))
    add(rgb,idx,c["apricot"],(fold<.10)*(k<.74)*go*.69)
    # Pleats on the two far returns, high percussion along the top.
    idx,d,side = v["echo"]
    pleat = abs(d-.62-.4*side*np.sin(t)-.36*bass)
    add(rgb,idx,c["slate"],(pleat<.14)*go*.46)
    add(rgb,idx,c["stitch"],(abs(d-1.55-.28*side*np.cos(t))<.105)*min(.58,e.air)*go)
    light = s.light*(.16+.84*min(1.,max(0.,s.togo/8)))
    rgb *= light
    # The two feet meet, then walk astride one seam. On alternate drops
    # start on a shoulder and let the seam tumble down to the other one.
    if paired:
        swing = (1.23 if act%2 else 1.38)*np.sin(t+(0 if act%2 else np.pi*.5))
        spread = .15+.075*np.sin(2*t)*v["foot"]
        if act==3:
            spread += .32*abs(np.sin(t*1.5))
        if n//8%2:
            spread *= -1
        points = (swing-spread,swing+spread)
    else:
        points = (-.79-.54*np.sin(t), .79+.54*np.cos(t*.73))
    left,right = abs(u-points[0]),abs(u-points[1])
    gap = np.minimum(left,right)
    size = .101+.05*note+.027*release
    heel = np.clip((size-gap)*57+.5,0,1)
    halo = np.clip((size+.09-gap)*12,0,1)
    space = light*np.clip((gap-size-.14)*14,0,1)
    gold = gold*space + (left<right)*halo*(.8+.29*note)
    blue = blue*space + (left>=right)*halo*(.95+.42*note)
    violet *= space
    white = heel*(.25+.39*note)*np.where(left<right,1.,.51)
    white += (abs(facing)<.24)*front*release*.35*space
    # Composite the ribbon only once, keeping both feet clear of the pleats.
    for k in range(3):
        rgb[i,k] = gold*warm[k]+blue*cool[k]+violet*c["fold"][k]+white*c["stitch"][k]
    rgb *= (.32+.68*min(1.,f.energy*3.5))*s.hero_light
