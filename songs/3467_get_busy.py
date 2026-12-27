"""Two beavers in a hurry. A kick sends another green swell under the dam.
A clap plants a stick between the front posts and the two builders trade places.
Each vocal attack finds a new leak. The dam breaks from below on the drop,
flinging the sticks overhead. Later the water comes over the top in two falls
and the builders race up the opposite banks to plug them."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "8904097_Get_Busy_Original_Mix", "artist": "", "bpm": 120.0, "seconds": 321}
SWATCHES = {"river":"#00e689", "spray":"#b7ffdd", "fur":"#cc490d", "willow":"#ffb356", "mud":"#962f04"}
KNOBS = {"current":Knob(1.,.3,2.),"timber":Knob(1.,.45,1.5)}
PADS = {"breach":Pad("fire","river"),"patch":Pad("fire","willow")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    path = np.where(abs(x)>abs(y),np.sign(x)*(2+y),x)
    return dict(hero=Hero("voice",270,1160),score=Score(),x=x,y=y,z=z,
                shore=np.flatnonzero((z>.81)&(y<.89)),path=path,
                bed=np.flatnonzero((y<-.82)&(z<.83)),post=np.flatnonzero(cube.posts),
                roof=np.flatnonzero((y>.83)&(z>-.68)),cross=np.flatnonzero(cube.diagonals),
                rim=(abs(z)>.95),grain=cube.rng.random(cube.n).astype(np.float32),
                clock=0.,kick=9.,slap=9.,leak=9.,age=99.,side=1, sticks=0, slot=0,
                level=.1, flow=0., breaks=0, base=0., power=0., full=.001, ready=False,
                low=0., target=.6, start=0, stride=0.)


def add(rgb, i, ink, mask):
    j = np.flatnonzero(mask>.01)
    rgb[i[j]] += ink*mask[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",270,1160),clock=0.,kick=9.,slap=9.,leak=9.,age=99.,
                 sticks=0, level=.1, breaks=0, base=0., power=0., full=.001, ready=False,
                 low=0., start=0, stride=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["clock"] += b
    v["age"] += b
    t = v["clock"]
    # A sustained dip primes the dam. Don't mistake a single drum for the river.
    wave = f.audio.wave
    amplitude = float(np.sqrt(np.mean(wave**2))) if wave is not None and len(wave) else f.energy
    v["base"] += (amplitude-v["base"])*(1-np.exp(-b/8))
    v["power"] += (amplitude-v["power"])*(1-np.exp(-b/1.1))
    v["full"] = max(.001,v["power"],v["full"]*np.exp(-b/220))
    load = v["power"]/v["full"]
    if load<.65 and t>6:
        v["low"] += b
        if v["low"]>1.6:
            v["ready"] = True
    else:
        v["low"] = 0.
    rush = v["ready"] and load>.75 and e.rumble>.24
    rise = v["power"]>1.36*v["base"] and load>.6 and t>16
    if ((s.drop or rush or rise) and v["age"]>19) or f.pad["breach"].pressed:
        v.update(age=0.,breaks=v["breaks"]+1,start=e.beats,sticks=0,ready=False,level=.95)
    age = v["age"]
    crest = min(1.,max(0.,(12-age)/4))
    tumble = v["breaks"]%2==0 and v["breaks"]>0
    go = max(crest,s.drive*(.32+.68*load))
    n = e.beats-v["start"]
    reverse, pair, scene = n//8%2, n//16%2, n//32%3
    v["flow"] += b*(.18+.68*e.rumble+.43*crest)*f.knob["current"]
    flow = v["flow"]
    v["kick"] = 0. if e.kick or age==0 else v["kick"]+b
    v["slap"] += b
    if e.snap or f.pad["patch"].pressed:
        v["slap"] = 0.
        v["side"] *= -1
        v["slot"] = v["sticks"]%6
        v["sticks"] += 1
    k, slap = v["kick"], v["slap"]
    v["leak"] += b
    if h.note:
        v.update(leak=0.,target=.18+.64*h.pitch)
    leak = v["leak"]
    count = min(6,v["sticks"])
    goal = .09+.086*count+.19*e.rumble
    if age<4:
        goal = 1-age/4
    v["level"] += (goal-v["level"])*(1-np.exp(-b/.5))
    level = v["level"]

    # Each kick pushes a convex wave over the uneven bed, right up to the crowd.
    i = v["bed"]
    x,z = v["x"][i],v["z"][i]
    along = z+.32*x*x+.09*np.sin(4*x+flow)
    ripple = (along*1.38-flow)%1
    weight = (.48+.46*go)*np.where(z<-.81,.14,1.)
    add(rgb,i,c["river"],weight*(ripple<.14+.13*e.rumble)*(v["grain"][i]>.19))
    swell = abs(along+1.05-2.42*k)
    add(rgb,i,c["river"],(swell<.24)*go)
    add(rgb,i,c["spray"],(swell<.084)*go*.76)

    # Log ends are staggered across the two front banks. In a breach they
    # fly out of their sockets in order and hang in the air for a beat.
    i = v["post"]
    x,z = v["x"][i],v["z"][i]
    y = (v["y"][i]+1)*.5
    stream = y+.075*np.sin(9*y+2.8*flow+x)-level-.20*e.thump
    wet = (stream<0)&(stream>-.15-.25*e.rumble)
    back = np.where(z>0,.44,.76)
    add(rgb,i,c["river"],wet*back*((z>0)|v["rim"][i])*(.56+.44*go))
    add(rgb,i,c["spray"],(abs(stream)<.045)*back*go)
    front = z>0
    height = (y-.094+.038*x*(1-2*reverse))/.134
    plank = np.floor(height)
    cell = height-plank
    # First stack up from below, then wedge repairs in from the top down.
    slot = 5-plank if scene==1 else plank
    timber = (slot<count)&(slot>=0)&front&(cell<.43*f.knob["timber"])
    leak_pos = abs(y-v["target"])
    gap = (leak_pos<.135)&((x*v["side"]>0)|bool(pair))&(leak<1.06)
    add(rgb,i,c["fur"],timber*~gap*(.57+.34*go))
    add(rgb,i,c["willow"],timber*~gap*((slot==v["slot"])|(cell<.085))*(.5+.5*e.crack))
    jet = np.maximum(0.,1-leak/1.06)
    add(rgb,i,c["river"],gap*(.62+.47*jet))
    add(rgb,i,c["spray"],gap*(leak_pos<.057)*jet)
    if age<5:
        d = (1-y if tumble else y)-.37*age
        add(rgb,i,c["river"],(abs(d)<.42)*(.67+.3*front))
        add(rgb,i,c["willow"],(abs(d-.24)<.07)*front)
    # Each clap throws a stick. At the break they all go at once.
    i = v["roof"]
    x,z = v["x"][i],v["z"][i]
    q = np.where(z>.8,x,np.sign(x)*(2-z))
    split = abs(q) if pair else q*v["side"]
    stick = abs(split+(.8 if not pair else 0)-2.22*slap)
    add(rgb,i,c["willow"],(stick<.38)*(slap<1.12)*(.4+.55*go))
    if crest:
        drift = abs(q)-age*(.57 if tumble else -.73)
        logs = (drift*1.72)%1
        add(rgb,i,c["willow"],(logs<.33)*crest)
        add(rgb,i,c["river"],(logs>.68)*crest*.72)
    else:
        add(rgb,i,c["mud"],(abs(q)<.16*count)*(.12+.67*go)*((q*2.5)%1<.34))

    # Each beaver runs a different route from the water to the latest hole.
    # Broad, flat tails slap down behind them. A pair of bright teeth leads.
    i = v["shore"]
    path = v["path"][i]
    # Two little bow waves divide at the centre of the dam.
    bow = abs(path)-.16-1.56*k
    add(rgb,i,c["river"],(abs(bow)<.17)*max(0.,1-k)*go)
    aim = 1.03+1.75*v["target"]
    v["stride"] += b*(.56+.82*go+e.thump*.82)
    for hand in (-1,1):
        rush = .5+.5*np.sin(v["stride"]+hand*(.86 if not pair else .19))
        at = .22+(aim-.22)*rush
        if crest:
            at = .32+2.18*abs(np.sin(.87*age+.42*hand))
        d = hand*path-at
        tail = abs(d+.45+.17*e.crack)
        body = abs(d)<.184
        j = np.flatnonzero(abs(d)<.274)
        rgb[i[j]] *= .08
        add(rgb,i,c["fur"],body*(.81+.21*rush))
        add(rgb,i,c["willow"],(abs(d-.128)<.048)*.93)
        active = hand==v["side"]
        add(rgb,i,c["mud"],(tail<.116+.132*e.crack*active)*(.65+.46*active))
        if active:
            add(rgb,i,c["spray"],(abs(tail-.49*slap)<.12)*max(0.,1-slap)*go)
    i = v["cross"]
    add(rgb,i,c["river"],(v["z"][i]>0)*(v["y"][i]<0)*(e.thump*.77+.2+crest*.28))
    rgb *= min(1.,.31+3*f.energy)*(.33+.48*load+.34*crest)*s.light
