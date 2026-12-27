"""Lightwave. A green signal ricochets inside a single glass fibre folded round
the crowd. Each clear tone sends a bright packet through the bends. The rose
amplifier tightens to the sub, then the cut end projects a widening cone over
the frame. The second break leaves two ends facing each other. They fire back
and forth, then split into a pair of fans on the last drop."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Lightwave", "artist": "Technimatic", "bpm": 174.0, "seconds": 316}
SWATCHES = {"glass": "#008685", "beam": "#00ffa1", "core": "#bdfff0", "coil": "#ff167c"}
KNOBS = {"bounce": Knob(1., .3, 1.8), "focus": Knob(1., .6, 1.4)}
PADS = {"send": Pad("fire","core"), "split": Pad("toggle","coil")}


def setup(cube):
    a = Place(cube)
    p = (cube.xyz/1.3).astype(np.float32)
    x,y,z = p.T
    # Distance along a square fibre with its cleave at the upper left.
    wall = abs(x)>abs(y)
    path = np.where(wall, np.where(x<0,1-y,5+y), np.where(y<0,3+x,7-x))
    inside = np.where(wall,abs(x),abs(y))
    front = (z>.77) & ~(cube.rails & (abs(z)<abs(x)))
    i = np.flatnonzero(front)
    # Different strips across a beam. A ray bouncing off the inner wall
    # appears on the outer one a moment later.
    lane = np.clip(6*(inside[i]-.89),-1,1)
    return dict(score=Score(), hero=Hero("lead",390,910), p=p, front=i, u=path[i],
                lane=lane, skin=(z[i]>.92) ^ (lane>0), diag=cube.diagonals[i],
                depth=np.flatnonzero(cube.rails & (abs(z)<abs(x))),
                clock=0., run=0., packets=[], note=5., pitch=.4, kick=9., snap=9.,
                side=1, base=0, drop=0, bass=0., turn=0., tick=0)


def add(rgb, indices, tone, amount):
    j = np.flatnonzero(amount>.01)
    idx = indices[j] if indices is not None else j
    for k in range(3):
        rgb[idx,k] += tone[k]*amount[j]


def cone(v,rgb,c,origin,target,spread,width,power,reach,tint):
    # Axial distance and exact radial distance to the axis of the fibre.
    axis = np.asarray(target,np.float32)-origin
    axis /= max(.01, np.linalg.norm(axis))
    x,y,z = (v["p"]-origin).T
    axial = x*axis[0]+y*axis[1]+z*axis[2]
    radial = np.sqrt(np.maximum(0,x*x+y*y+z*z-axial*axial))
    d = radial-axial*spread
    inside = (axial>0)&(axial<reach)
    rim = np.clip(1.2-abs(d)/width,0,1)*inside
    add(rgb,None,tint, rim*power)
    add(rgb,None,c["core"], (abs(d)<.24*width)*inside*power*.64)
    add(rgb,None,c["glass"], inside*(d<-.6*width)*(d>-1.5*width)*power*.42)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",390,910), clock=0., run=0., packets=[], note=5.,
                 kick=9., snap=9., side=1, base=0, drop=0, bass=0., turn=0., tick=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(base=e.beats, drop=s.drops, run=0., turn=0., packets=[])
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.001) or s.drops
    n = e.beats-v["base"]
    mirror,fold,act = n//8%2, n//16%2, s.scene%3
    blast = min(1., max(0., (10-s.since)/2))
    go = max(s.drive,blast)
    open_end = v["drop"] and (s.storm>.62 or go>.6)
    v["clock"] += dt
    v["note"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["side"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.17))
    bass,k,snap = v["bass"],v["kick"],v["snap"]
    v["run"] += dt*(.24+.68*go+.30*bass)*(-1 if mirror else 1)
    v["turn"] += dt*(.28+.35*go+.26*bass)
    t,u,i = v["clock"],v["u"],v["front"]
    # A single continuous strand, then a second reflection in the lower bend.
    # The glancing ray crosses between the strips at each reflection.
    zig = np.sin((u*3.14*f.knob["bounce"]-v["run"]*3.14))
    ray = (v["lane"]*zig>-.09) | v["diag"]
    travel = np.abs(u-4) if fold else u
    wave = .5+.5*np.cos(2.36*travel-3.14*v["run"])
    lit = (wave>(.68-.14*go)) & (v["skin"] | v["diag"])
    add(rgb,i,c["glass"], lit*(.31+.39*wave))
    add(rgb,i,c["beam"], ray*(wave>(.91-.09*go))*(.19+.38*wave)*(.6+.4*go))
    # Rose gain coil. On a bass note wind it out toward both posts.
    centre = 3+.32*np.sin(.78*t)
    winding = (u-centre)*(2.45 if not fold else 1.68)+.16*v["lane"]-.27*v["run"]
    coil = abs(winding-np.rint(winding))<.18+.10*bass
    gain = abs(u-centre)<(.52+1.20*bass+.28*blast)
    add(rgb,i,c["coil"], coil*gain*(.45+.54*bass))
    # Two kick fronts squeeze through the lower bends. The snare pulls a
    # pink reflection out of a different end of the top beam on every hit.
    if k<1.1:
        dist = abs(abs(u-3)-(.12+2.86*k))
        add(rgb,i,c["beam"], (dist<.32)*go*.76*min(1.,(1.1-k)*3))
        add(rgb,i,c["core"], (dist<.085)*go*.39)
    if snap<1.25:
        off = abs(u-(7 if not fold else 3))
        slash = abs(off-.06-2.6*snap)
        add(rgb,i,c["coil"], (slash<.38)*min(1.,1.25-snap)*(.23+.55*go))
    j = v["depth"]
    x,y,z = v["p"][j].T
    echo = abs(z-.78*np.cos(.785*t+np.sign(x*y)*1.45))
    add(rgb,j,c["glass"], (echo<.10+.16*bass)*(.34+.4*go))
    hat = max(0.,1-abs(f.audio.beat-.51)*5)*min(1.,4*e.air)
    add(rgb,j,c["core"], (abs(z-.35*np.sign(x))<.2)*hat)
    if snap<1:
        add(rgb,j,c["coil"], (abs(z-(.95-2*snap))<.36)*(y*v["side"]>0)*go)
    # The first fan spreads from the cut. It rotates out of the front plane,
    # turns into a pair of scissors, then skims the glass from end to end.
    dual = f.pad["split"].active or (v["drop"]>=3 and open_end and (blast or mirror)) or (fold and act==1)
    if open_end or f.pad["split"].active:
        turn = v["turn"]
        flip = (-1 if mirror else 1) if v["drop"]==2 else (1 if act!=1 else -1)
        for ray_no in range(2 if dual else 1):
            sign = flip*(1-2*ray_no)
            apex = np.array([-sign,1,1],np.float32)
            aim = (sign*(.48+.64*np.cos(turn)), -.67+.61*np.sin(turn),
                   .68-1.26*abs(np.sin(turn*.46)))
            if act==2:
                aim = (sign, np.sin(turn), .7)
            spread = (.19+.16*bass+.12*e.crack+.11*blast)*f.knob["focus"]
            cone(v,rgb,c,apex,aim,spread,(.16+.14*blast)*(.73 if dual else 1.), (.54+.36*go)*(1-.20*ray_no),
                 .58+s.since*3., c["coil"] if ray_no else c["beam"])
    # Behind the open end the sheath goes dark, revealing the free ray.
    if open_end:
        if v["drop"]>=3:
            # The two cut ends bite into opposite jambs. Leave the pink
            # crossbar between them, split from its centre on each snare.
            distance = abs(u-1)
            jamb = np.minimum(distance,abs(u-5))
            rgb[i[jamb<.86]] *= .08
            fan = abs(u-7)
            add(rgb,i,c["coil"], (fan<1.12)*(fan>.06+.60*e.crack)*(.58+.28*blast))
            add(rgb,i,c["core"], (abs(jamb-.75*e.thump)<.12)*.76)
        else:
            rgb[i[abs(u-(3 if mirror else 7))<1.5]] *= .10
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # Lead. Each new attack or held pitch change injects a separate packet.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.32) or f.pad["send"].pressed or s.drop:
        v.update(note=0.,pitch=h.pitch,tick=v["tick"]+1)
        direction = -1 if mirror else 1
        start = (0.,2.,4.,6.)[v["tick"]%4] if open_end else (0. if direction>0 else 8.)
        v["packets"] = v["packets"][-2:]+[[start,direction,0.,1.+.75*h.pitch]]
    for packet in v["packets"]:
        at,way,age,speed = packet
        packet[2] += dt
        packet[0] += way*dt*speed*(.76+.68*go)*(1.65 if (at-3)*way>0 else 1.)
        lag = (at-u)*way
        beam = np.clip(1-abs(lag-.14)/.47,0,1)
        light = max(0.,1-age/4)*(.82+.45*(abs(at-3)<1.2))*s.hero_light
        add(rgb,i,c["beam"], beam*light)
        add(rgb,i,c["core"], (abs(lag)<.16)*light)
    v["packets"] = [p for p in v["packets"] if -1<p[0]<9 and p[2]<4]
    rgb *= min(1.,.24+3.8*f.energy)
