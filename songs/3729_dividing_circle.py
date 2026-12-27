"""The Nth degree. A single ice-blue sector on the front dial splits in
two, four and eight on successive lead notes. In the break the two jaws
drift apart and line up at zero during the build. The drop spins out the
divisions in one fan. On the reprise the scales run in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "The Nthº", "artist": "OVERWERK", "bpm": 128.0, "seconds": 292}
SWATCHES = {"glass":"#004aff", "arc":"#00cbff", "ice":"#cafbff", "scale":"#2018be"}
KNOBS = {"aperture": Knob(1.,.55,1.48), "inertia": Knob(.23,.055,.64)}
PADS = {"bisect": Pad("fire","ice"), "counterturn": Pad("toggle","arc")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T/1.3
    theta = (np.arctan2(x,y)/(2*np.pi))%1
    # Tick marks stay still. The outer and inner scales are slightly
    # mismatched, like the scales of a vernier.
    front = np.flatnonzero(z>.69)
    depth = np.flatnonzero(abs(z)<=.69)
    rear = np.flatnonzero(z<-.69)
    outer = np.maximum(abs(x),abs(y))>.91
    ticks = theta[front]*np.where(outer[front],32,30)
    return dict(score=Score(), hero=Hero("lead",340,850), front=front, depth=depth,
                rear=rear, a=theta[front], b=theta[rear], ray=theta[depth],
                d=.5-z[depth]/1.38, rim=outer[front], ticks=(abs(ticks-np.rint(ticks))<.134),
                twist=.0, want=.0, angle=.0, note=9., pitch=.4, step=0, kick=9.,
                snap=9., side=1, start=0, low=0., drop=0, clock=0., origin=0.)


def arc(turn):
    return turn-np.rint(turn)


def draw(rgb, leds, col, level):
    ix = np.flatnonzero(level>.008)
    rgb[leds[ix]] += level[ix,None]*col


def render(f,rgb):
    v,c,k = f.state,f.colour,f.knob
    if f.discontinuity:
        v.update(hero=Hero("lead",340,850), twist=0., want=0., angle=0., note=9.,
                 pitch=.4, step=0, kick=9., snap=9., side=1, start=0, low=0.,
                 drop=0, clock=0., origin=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, drop=s.drops, step=0, twist=0., want=0., angle=0., origin=0.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    mirror = (v["drop"]>=2) ^ f.pad["counterturn"].active
    way = -1 if (n//16%2)^mirror else 1
    fan = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,fan)
    build = np.clip(1-s.togo/12,0.,1.)
    v["clock"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.13))
    if e.snap:
        v["side"] *= -1
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.135 and v["note"]>.21) or f.pad["bisect"].pressed:
        v.update(note=0., pitch=h.pitch, step=(v["step"]+1)%6)
        v["want"] += way*(1+round(h.pitch*3))/32
        v["origin"] = v["angle"]
    # The lead turns the index one to four notches. Bass keeps the dial
    # coasting between notes. A soft spring pulls it back to zero.
    v["twist"] += dt*way*(.018+go*(.045+.088*v["low"])+.16*fan)
    target = v["twist"]+v["want"]
    v["angle"] += (target-v["angle"])*(1-np.exp(-dt/k["inertia"]))
    angle = v["angle"] - build*arc(v["angle"])
    low, kick, snap = v["low"],v["kick"],v["snap"]
    stroke = max(np.exp(-v["note"]/.37),h.level*.72)
    divisions = (1,2,4,8,4,2)[v["step"]]
    sparse = go<.4 or (s.opened<15 and not v["drop"])
    if sparse:
        divisions = min(2,divisions)
    if fan or (s.scene%2 and go>.55):
        divisions = max(4,divisions)
    if n//8%2 and divisions<8 and go>.6:
        divisions *= 2
    # The bright leading edge is followed by a hard dark notch, then a
    # much broader facet. On the second drop the inner ring peels away.
    j,a = v["front"],v["a"]
    inner = ~v["rim"]
    offset = (-2*angle if mirror else .19/divisions)*inner
    gap = arc((a-angle-offset)*divisions)
    long = (.18+.11*low+.14*fan)*k["aperture"]
    facet = np.clip((long*.5-abs(gap))*42+.5,0,1)
    draw(rgb,j,c["glass"],facet*(.51+.38*go+.24*fan))
    draw(rgb,j,c["arc"],facet*np.clip(.5+gap/long,0,1)*(.46+.49*go))
    # A separate pair of calipers measures the last note, even when
    # there is no rhythm. Register changes are visible as a change of span.
    reach = (.049+.201*v["pitch"]+.021*np.sin(.72*v["clock"]))*(1-build)
    dist = abs(abs(arc(a-angle))-reach)
    jaw = np.clip((.023+.013*stroke-dist)*172,0,1)
    # Clap swings a narrow blade across half a turn, alternating hands.
    sweep = v["side"]*(.48*min(1.,snap*1.7)**.7)
    blade = np.clip((.085-abs(arc(a-angle-sweep)))*42,0,1)*max(0.,1-snap)
    draw(rgb,j,c["arc"],blade*(.18+.49*go))
    hat = min(1.,3.5*e.air)*max(0.,1-abs(f.audio.beat-.5)*5)
    draw(rgb,j,c["ice"],v["ticks"]*(gap<-.11)*(.12+.38*hat))
    # Kick drives the hub back through the four corner shafts. Bass
    # winds the rear scale out of alignment, one division at a time.
    j,d = v["depth"],v["d"]
    if n//8%2:
        d = 1-d
    if mirror:
        d = np.where(np.sin(v["ray"]*4*np.pi)>0,d,1-d)
    thrust = d-1.59*kick
    bolt = np.clip((.165+.07*fan-abs(thrust))*23,0,1)
    draw(rgb,j,c["arc"],bolt*go*.77)
    rack = arc(d*2-.86*low+v["ray"]*2+angle)
    draw(rgb,j,c["scale"],(abs(rack)<.084+.04*fan)*go*.87)
    j = v["rear"]
    phase = v["b"]+angle*(1 if mirror else -.57)+low*.12
    error = arc(phase*(divisions+1))
    draw(rgb,j,c["glass"],(abs(error)<.067+.055*fan)*(.08+.48*go)*(not sparse))
    draw(rgb,j,c["arc"],(abs(error)<.037)*fan*.71)
    rgb *= (1-.74*build)*s.light
    j = v["front"]
    # A fresh cut at the origin is left behind as each new sector opens.
    old = abs(arc(a-v["origin"]))
    draw(rgb,j,c["arc"],(old<.049)*np.exp(-v["note"]/.42)*s.hero_light)
    draw(rgb,j,c["ice"],jaw*(.49+.36*stroke)*s.hero_light)
    np.minimum(rgb,.84,out=rgb)
    rgb *= min(1.,.24+3.4*f.energy)
