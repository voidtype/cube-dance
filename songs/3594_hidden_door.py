"""The last red sun finds the hidden door in the mountain. A thrush taps
at the sill beneath a broken crown of ice. Each high note cuts a new ward
in a copper key. The drop shoots a crack up the jamb and swings the stone
out, exposing the dragon's hoard. Next time the hinge changes sides and
on the final turn both doors break open, breathing fire towards us."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lonely Mountain", "artist": "Feed Me", "bpm": 127.03, "seconds": 340}
SWATCHES = {"slate": "#355891", "frost": "#96ddff", "sun": "#fa1a03",
            "copper": "#ff5506", "gold": "#ffb00d", "hot": "#fff3a7"}
KNOBS = {"crag": Knob(1., .55, 1.6), "breath": Knob(1., .25, 1.7)}
PADS = {"unlock": Pad("fire", "gold"), "twin": Pad("hold", "copper")}


def setup(cube):
    x,y,z = (cube.xyz/1.22).astype('f').T
    # The two flanks are seen in profile along the front lintel.
    roof = np.flatnonzero(~cube.posts & (y>0) & (z>-.46))
    sill = np.flatnonzero(~cube.posts & (y<0) & (z>-.7))
    post = np.flatnonzero(cube.posts)
    edge = abs(x)>abs(z)
    path = np.where(edge,np.sign(x)*(2-z),x)
    ridge = abs(path[roof])+.085*np.sin(27*x[roof])+.05*np.sin(41*z[roof])
    outside = abs(x[post])+abs(z[post])>1.94
    return dict(score=Score(), hero=Hero("lead",335,1100), roof=roof, sill=sill,
                post=post, ridge=ridge, path=path, out=outside, x=x, y=y, z=z,
                vein=np.sin(12*path[sill]+3*y[sill]), grain=cube.rng.random(cube.n).astype('f'),
                t=0., kick=9., clap=9., tap=9., key=.5, step=0, open=99., start=0,
                act=0, low=0., sun=.87, swing=0., burn=0., plume=0., wing=1)


def add(rgb,i,tone,mask):
    j = np.flatnonzero(mask>.008)
    if j.size:
        rgb[i[j]] += tone*mask[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",335,1100), t=0., kick=9., clap=9., tap=9.,
                 step=0, open=99., start=0, act=0, low=0., sun=.87, swing=0., burn=0., plume=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    if s.drop:
        v["act"] = s.drops
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["act"] = max(s.drops,sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                                       for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    if s.drop or f.pad["unlock"].pressed:
        v.update(open=0., swing=0., burn=1., start=e.beats, plume=0.)
    else:
        v["open"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    if e.snap:
        v["wing"] *= -1
    v["tap"] += dt
    if h.note or (h.on and abs(h.pitch-v["key"])>.14 and v["tap"]>.24):
        v.update(tap=0., key=h.pitch, step=v["step"]+1)
    t,k,a,r = v["t"], v["kick"], v["clap"], v["open"]
    n,act = e.beats-v["start"],v["act"]
    forced = min(1.,max(0.,11-r))
    drive = max(forced,s.drive)
    inside = max(forced, s.storm if act and s.drive>.36 else 0.)
    v["burn"] += (inside-v["burn"])*(1-np.exp(-dt/1.8))
    heat = v["burn"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.11))
    bass = v["low"]
    tap = np.exp(-v["tap"]/.35)
    voice = max(tap,h.level)
    v["plume"] += dt*(.38+1.13*bass+.6*voice)
    flame = v["plume"]
    side = -1 if (act==2) ^ bool(s.scene%2 and heat>.6) else 1
    double = f.pad["twin"].held or (act>=3 and heat>.48)
    lean = np.sin(t*np.pi/8)
    about = max(0.,1-s.togo/32)
    # Project a hinged stone onto the threshold and lintel. The edge
    # accelerates away from the lock, hangs, then swings back on the bass.
    if r<3:
        v["swing"] = min(1.,max(0.,(r-.38)/2.18))**1.6
    else:
        target = (.4+.39*bass+.13*np.sin(t*np.pi/(2 if n//8%2 else 4)))*heat
        v["swing"] += (target-v["swing"])*(1-np.exp(-dt/.26))
    arc = 1.94*(1-np.cos(1.51*v["swing"]))
    def gap(i):
        u = v["path"][i]
        return abs(u)-.54*arc if double else 1-side*u-arc

    # A cold crown of rock. Bass opens black fissures between the
    # facets, and on a snare a chunk shears off into the valley.
    i = v["roof"]
    u = v["path"][i]
    ridge = v["ridge"]*f.knob["crag"]
    line = .39+.23*bass+.13*lean
    cold = 1-.85*heat
    ice = np.clip((line+.125-ridge)*16,0,1)
    ice *= (abs(u)>.105+.09*lean) | (v["y"][i]>1.)
    add(rgb,i,c["slate"],ice*cold*(.36+.32*drive))
    add(rgb,i,c["frost"],(abs(ridge-line)<.091)*cold*(.49+.45*e.air))
    if a<1:
        shard = abs(u-v["wing"]*(.23+1.6*a))
        add(rgb,i,c["frost"] if heat<.55 else c["hot"],(shard<.33)*(.9-.76*a)*(.46+.54*drive))
    if heat>.06:
        # Light under the lintel waits for the fracture to reach it.
        arrived = np.clip((r-.35)*4,0,1)
        d = gap(i)
        lintel = abs(d)<.15+.22*forced
        ember = np.sin(9*u-4*flame+.8*np.sin(15*u+flame))
        add(rgb,i,c["sun"],(d<0)*(ember>-.12)*heat)
        add(rgb,i,c["gold"],lintel*heat*arrived*(.68+.31*voice))
        add(rgb,i,c["hot"],(abs(d)<.063)*voice*heat*arrived)
    # The mountain splits under the kick. Ore behind the fault trembles
    # in the shape of the low end. The thrush strikes the same stone twice.
    i = v["sill"]
    u = v["path"][i]
    fault = abs(u-.21*lean)
    strike = abs(fault-(.12+min(k,1.)*1.7))
    ore = np.sin(7*fault+4*bass+.7*v["vein"]+n//16%2)
    bed = (ore>.29)&(fault<.89+1.19*bass)
    add(rgb,i,c["slate"]*(1-heat)+c["copper"]*heat,bed*(.43+.55*drive))
    if k<1:
        add(rgb,i,c["gold"] if heat>.5 else c["sun"],(strike<.31)*(.42+.56*drive)*(1-k**3))
        add(rgb,i,c["hot"],(strike<.058)*drive*.71)
    if heat<.55:
        bird = -.62+.28*lean+.11*np.sin(2*t)
        add(rgb,i,c["copper"],(abs(u-bird)<.135+.11*e.crack)*(.6+.36*e.crack))
        add(rgb,i,c["frost"],(abs(u-bird-.15)<.08)*(.44+.56*e.crack))
        if about>.01:
            ray = -.92+1.86*min(1.,about*1.28)
            add(rgb,i,c["gold"],(u<ray)*(u>-1.)*(v["grain"][i]>.46)*about)
    else:
        d = gap(i)
        add(rgb,i,c["gold"],(abs(d)<.25)*heat)
        coins = (v["grain"][i]>.77)&(d<.2)&(np.cos(15*u+5*flame)>.0)
        add(rgb,i,c["hot"],coins*heat)
    if forced:
        # A fan of light travels along the depth rails from inside the
        # door. Narrow bands of coins catch in it behind the moving lip.
        for beam in (v["roof"],v["sill"]):
            edge = v["x"][beam]*side
            depth = v["z"][beam]
            if double:
                edge = abs(edge)
            front = .82-1.11*np.cos(np.pi*r/2)
            spill = (abs(depth-front)<.52)&(edge>.84)&(depth<.89)
            add(rgb,beam,c["copper"],spill*forced*.96)
            add(rgb,beam,c["gold"],(abs(depth-front)<.22)*spill*forced)
            add(rgb,beam,c["hot"],(v["grain"][beam]>.88)*spill*forced)
    # Behind the crags the setting sun is in two pieces, separated
    # by a black horizon. The shaft of copper catches the keyhole last.
    i = v["post"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    front = z>0
    lock = (x*side>0)|double
    aimed = .49+.25*np.cos(t*.18)-1.36*about
    v["sun"] += (aimed-v["sun"])*(1-np.exp(-dt/1.04))
    disc = y-v["sun"]-.14*v["out"]
    if heat<.88:
        show = (x<0)*np.where(front,1.,.34)*cold
        add(rgb,i,c["sun"],(abs(disc)<.36)*(abs(disc+.17)>.05)*show)
        add(rgb,i,c["copper"],(abs(disc)<.12)*show*.72)
        spur = abs(y+.54-.21*lean-.18*np.sign(x))
        add(rgb,i,c["slate"],(spur<.13+.25*bass)*front*cold*(.44+.35*drive))
    if a<1:
        add(rgb,i,c["copper"] if heat>.55 else c["frost"],
            (abs(y-.86+1.87*a)<.27)*(x*v["wing"]>0)*front*(.79-.5*a))
    if heat>.07:
        # First the absolute vertical cut. Then the fire curls along
        # the other side in staggered tongues, surging on each bass hit.
        slit = y+1.07-.12*v["out"]
        crack = (slit<.46+3.05*r)*lock*front
        bright = max(0.,min(1.,3-r))
        add(rgb,i,c["gold"],crack*bright)
        add(rgb,i,c["hot"],(abs(slit-.46-3.05*r)<.29)*lock*front)
        if forced:
            seam = (v["out"] & lock & front)
            add(rgb,i,c["gold"],seam*(slit<.46+3.05*r)*forced*.76)
        twist = np.sin(6*y-3*flame+2*x+.83*v["out"]+s.scene)
        plume = (twist>.47-.39*bass)&(y<-.13+1.04*bass+.37*voice)
        far = (~front)&(x*side<0)&(n//8%2==0)
        fire = plume*(front|far)*np.where(front,1.,.36)*heat*f.knob["breath"]
        add(rgb,i,c["copper"],fire*.89)
        add(rgb,i,c["gold"],fire*(twist>.87)*.79)
    rgb *= s.light*(.18+.82*np.clip(s.togo/8,0,1))
    # Lead notes turn the key a tooth at a time. When the slab opens,
    # the very same movement becomes a gold slit in the dragon's eye.
    pin = -.56+1.09*v["key"]+.15*np.sin(t*.7)
    if about:
        pin += (-.42-pin)*about
    q = y-pin
    eye = abs(q)<.19+.21*voice
    tooth = (abs(q-.45+.14*(v["step"]%3))<.067)&v["out"]
    target = lock&front
    add(rgb,i,c["copper"]*(1-heat)+c["gold"]*heat,(eye|tooth)*target*(.64+.36*voice)*s.hero_light)
    add(rgb,i,c["hot"],(abs(q)<.068+.085*tap)*target*(.5+.48*voice)*s.hero_light)
    rgb *= min(1.,.19+3*f.energy)
    np.minimum(rgb,.89,out=rgb)
