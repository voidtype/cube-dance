"""Shank. A spoon handle saws across a concrete sill. Every low snarl
reverses the stroke, grinding down the bowl, throwing a longer orange burr.
A warder's lamp swings past and the steel disappears. On the drop it goes
clean through one side, leaving a hot split. Later the cut runs up the bars,
through the ceiling, and finally both ways from the same point."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shank", "artist": "Halogenix", "bpm": 172.16, "seconds": 324}
SWATCHES = {"sill": "#485566", "steel": "#9bb3bf", "point": "#f5fcff",
            "grit": "#ff5300", "rust": "#d72a00", "lamp": "#dfff8f"}
KNOBS = {"stroke": Knob(1.,.45,1.32), "grit": Knob(1.,.15,1.75)}
PADS = {"thrust": Pad("fire","point"), "search": Pad("hold","lamp")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # A single tape measure bent around the front. Zero at the workbench.
    post = cube.posts | (cube.corners & (np.abs(y)<.94))
    i = np.flatnonzero((z>.78) & (post | (np.abs(x)<.91) | cube.corners))
    tape = np.where(post, np.sign(x)*(2+y), np.where(y<0,x,4*np.sign(x)-x))
    j = np.flatnonzero(post)
    k = np.flatnonzero(~post)
    across = np.where(np.abs(z)>.81,x,z)
    grain = cube.rng.random(cube.n).astype(np.float32)
    outer = (np.abs(x)+np.abs(y)+np.abs(z)-np.minimum(np.abs(x),np.minimum(np.abs(y),np.abs(z))))>1.86
    # Three thrusts. The depth rods start at a front corner, so the
    # white cut can carry on into the room when it leaves the front.
    paths=[]
    for floor,way in ((-1,1),(1,-1),(-1,-1)):
        near = (floor*y>.79) & (z>.8)
        deep = (floor*y>.79) & (x*way>.8) & ~near
        ids = np.flatnonzero(near|deep)
        paths.append((ids,np.where(near,way*x+1,3-z)[ids]))
    return dict(score=Score(), hero=Hero("lead",302,590), i=i, j=j, k=k, y=y[j], x=x, z=z,
                tape=tape[i], rods=outer[i], ledge=y[k]<0, flat=across[k], rough=grain[k],
                paths=paths, grain=grain[j], front=z[j]>0, side=np.sign(x[j]),
                bank=np.clip((z[k]+.45)*.83,0,1), outer=outer, sweep=(x+.51*z+.49*y),
                clock=0., motion=0., from_x=0., to_x=.47, age=1., direction=1,
                kick=9., snap=9., note=9., thrust=9., count=0, drop=0, start=0,
                cut=0, shower=1, low=0., pitch=.5, chorus=False, landed=99., glance=0.)


def put(rgb, i, tone, value):
    q = np.flatnonzero(value>.01)
    if q.size:
        rgb[i[q]] += tone*value[q,None].astype(np.float32)


def render(f,rgb):
    d,c = f.state,f.colour
    if f.discontinuity:
        d.update(motion=0., from_x=0., to_x=.47, age=1., kick=9., snap=9., note=9.,
                 thrust=9., start=0, count=0, drop=0, low=0., chorus=False, landed=99., glance=0., hero=Hero("lead",302,590))
    h = d["hero"]
    s = d["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    for name in ("clock","kick","snap","note","thrust","age"):
        d[name]+=b
    # The first strike belongs to the phrase edge, even if the bass
    # confirms it one beat later. Keep one trigger for those two cues.
    d["landed"] += b
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    edge = chorus and not d["chorus"] and f.energy>.15 and (h.on or e.rumble>.15 or e.air>.1)
    d["chorus"] = chorus
    land = (edge or s.drop) and d["landed"]>12
    if land:
        d.update(drop=max(1,s.drops),start=e.beats,landed=0.)
        if f.track and f.track.phrase:
            d["drop"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.09)
    n = e.beats-d["start"]
    act = (n//32+max(0,d["drop"]-1))%4
    burst = min(1.,max(0.,(10-d["landed"])*.5))
    go = max(s.drive,burst)
    if not d["drop"]:
        go *= min(1.,.17+s.opened/30)
    hard = d["drop"] and (s.storm>.56 or burst>.5) and go>.35
    if e.kick or land:
        d["kick"]=0.
    if e.snap or land:
        d.update(snap=0., shower=-d["shower"])
    note = h.note or (h.on and abs(h.pitch-d["pitch"])>.24 and d["note"]>.28)
    if note:
        d.update(note=0., pitch=float(h.pitch))
    if note or (e.kick and d["age"]>.52):
        d["count"]+=1
        d["direction"]*=-1
        dest = d["direction"]*(.51+.36*d["pitch"])*f.knob["stroke"]
        d.update(from_x=d["motion"],to_x=dest,age=0.)
    if land or f.pad["thrust"].pressed or (hard and n%16==0 and e.kick and d["thrust"]>8):
        d.update(thrust=0., cut=(max(0,d["drop"]-1)+n//16)%3)
    d["low"] += (e.rumble-d["low"])*(1-np.exp(-b/.14))
    low = float(d["low"])
    k,snap,t = d["kick"],d["snap"],d["clock"]
    punch = d["thrust"]
    way = d["direction"]
    u = min(1.,d["age"]*(1.35+1.4*go))
    d["motion"] = d["from_x"]+(d["to_x"]-d["from_x"])*u*u*(3-2*u)
    hit = max(np.exp(-d["note"]/.42),h.level*.58)
    keen = min(1.,d["count"]/34)
    # The lamp is a diagonal strip with a moving black grille in front.
    check = f.pad["search"].held or (not hard and (n%32>=25 or s.calm>6))
    d["glance"] += (float(check)-d["glance"])*(1-np.exp(-b/.39))
    lamp = d["glance"]
    beam = 1.55*np.sin(t*.74)
    hide = lamp*max(0.,1-abs(beam-d["motion"])/.9)
    if lamp>.02:
        dist = np.abs(d["sweep"]-beam)
        q = np.flatnonzero((dist<.36)&(d["outer"]|(dist<.12)))
        rgb[q] += c["lamp"]*(.61*lamp*(1-dist[q]/.43))[:,None]

    # Concrete and rust scale. Each sub note prises open a long crack
    # from a corner. The crack swaps sides every two bars.
    i=d["k"]
    x,base,grain = d["flat"],d["ledge"],d["rough"]
    front=d["bank"]
    sign = 1 if n//8%2 else -1
    groove = np.abs(x+.32*sign)
    ledge = base & (grain>.18) & (groove<.51+.19*low)
    put(rgb,i,c["sill"],ledge*front*(.46+.23*go))
    cleft = x*sign if act in (0,2) else 2*np.abs(x)-1
    torn = cleft>.72-.98*low-.25*burst
    bars = ~base if act!=3 else base
    put(rgb,i,c["rust"],bars*torn*front*go*(.44+.47*low))
    put(rgb,i,c["grit"],bars*(np.abs(cleft-.72+.98*low+.25*burst)<.095)*front*go)
    # A heavy foot hammers the cell bars from below. A snare sprays grit
    # out of the vice, which rises ballistically, hangs, then tumbles back.
    j = d["j"]
    y,side = d["y"],d["side"]
    face = np.where(d["front"],1.,.52*burst+.36*go*(side==sign)).astype(np.float32)
    y0 = -y if hard and act==1 else y
    shock = 2.65*k-y0-1
    force = np.clip(1-shock/.78,0,1)*(shock>-.08)
    put(rgb,j,c["steel"],force*face*go*.52)
    jaw = .24+.32*low+.19*e.thump
    gap = np.abs(y0+.84-.37*side*sign)
    put(rgb,j,c["rust"],(gap<jaw)*face*go*(.47+.37*low))
    if snap<2.3:
        spray = d["grain"]
        lift = (3.64+.68*spray)*snap-2.15*snap*snap
        grit = np.abs(y0+1-lift+.34*spray)
        active = (side==d["shower"]) | (burst>.3) | (n//16%2==1)
        flecks = (grit<.34+.19*go)&(spray<.32+.31*f.knob["grit"])
        put(rgb,j,c["grit"],flecks*active*face*(.32+.65*go))
        put(rgb,j,c["point"],flecks*active*face*(spray<.063)*.52)
    dim = s.light*(.20+.80*np.clip(s.togo/8,0,1))
    rgb *= max(dim,burst)*(1-.27*hit)*(.38+.62*min(1.,punch*1.14))

    # Work the spoon back and forth. After the first thrust the handle
    # can ride up either jamb or scrape along the lintel upside down.
    i, tape = d["i"], d["tape"]
    centre = 0.
    if hard and punch>1.28:
        centre = (0.,2.*sign,4.,-2.*sign)[(act+n//8)%4]
    delta = tape-centre-d["motion"]
    behind = -way*(delta-8*np.rint(delta/8))
    length = .57+.35*low+.38*hit+.3*burst
    width = d["rods"] | (behind>.5*length*keen) | (hit>.76)
    steel = (behind>0)&(behind<length)&width
    gleam = (1-hide)*s.hero_light*min(1.,punch*.92)
    put(rgb,i,c["steel"],steel*gleam*(.34+.26*keen+.17*hit))
    put(rgb,i,c["point"],(np.abs(behind)<.082+.13*hit)*gleam*(.61+.29*hit))
    put(rgb,i,c["grit"],(behind<-.09)*(behind>-.14-.46*hit)*gleam*f.knob["grit"])
    # White edge and fading kerf. The blade passes the far corner in one beat.
    if punch<2.4:
        i,path=d["paths"][d["cut"]]
        lag = 1.97+2.75*punch-path
        put(rgb,i,c["grit"],(lag>.6)*(lag<3.6)*np.clip(1-lag/4,0,1))
        put(rgb,i,c["point"],(lag>0)*(lag<2.17)*1.05)
        if d["drop"]>=3:
            j,other=d["paths"][0]
            lag = 1.1+2.75*punch-other
            put(rgb,j,c["grit"],(lag>0)*(lag<1.55)*.82)
    # Leave headroom where steel, hot swarf and the kick coincide.
    # The bare thrust alone gets the last bit of white.
    ceiling = .77+.19*max(0.,1.-punch)
    np.minimum(rgb,ceiling,out=rgb)
    rgb *= min(1.,.23+3*f.energy)
