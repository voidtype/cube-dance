"""Sweat on a locomotive footplate. The kick knocks the iron doors apart,
the bass feeds the grate and a clap sends a shovelful of coals inside.
Every syllable shakes salt-white sweat down the front of the engine.
The latch fails at the drop. The fire comes roaring forward from the
back wall, first as one white heart, then as twin burners, then sideways
as the whole draught turns on its side. The beads turn to steam."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Sweat", "artist": "Essel", "bpm": 127.0, "seconds": 304}
SWATCHES = {"iron": "#870021", "coal": "#ff1902", "flame": "#ff880b",
            "heat": "#fff098", "salt": "#f3faff"}
KNOBS = {"draught": Knob(1.,.45,1.48), "beads": Knob(1.,.45,1.7)}
PADS = {"shovel": Pad("fire","flame"), "jam": Pad("hold","coal")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).T
    face = np.flatnonzero(cube.edges & (z>.78))
    flank = np.flatnonzero(cube.rails & (abs(z)<.78))
    back = np.flatnonzero(cube.edges & (z<-.78))
    hinges = np.flatnonzero(cube.corners & (z>0))
    post = np.flatnonzero(cube.posts & (z>.8))
    return dict(score=Score(), hero=Hero("voice",295,1020), x=x,y=y,z=z,
                face=face, flank=flank, back=back, hinges=hinges, post=post,
                diag=cube.diagonals, vertical=cube.posts, grain=cube.rng.random(cube.n).astype(np.float32),
                time=0., kick=9., snare=9., low=0., gate=0., side=1, start=0, fire=0,
                beads=[], pitch=.5, note=9., hand=1, jam=0., steam=0., coal=0.)


def add(rgb,i,tone,a):
    j = np.flatnonzero(a>.009)
    rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",295,1020),kick=9.,snare=9.,note=9.,start=0,fire=0,
                 low=0.,gate=0.,jam=0.,steam=0.,beads=[],coal=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        number = s.drops
        if f.track and f.track.phrase:
            ph = f.track.phrases
            number = sum(part.kind=="chorus" and (j==0 or ph[j-1].kind!="chorus")
                         and part.time<=(f.track.elapsed or 0)+.5*s.span for j,part in enumerate(ph))
        v.update(start=e.beats, fire=max(1,number), gate=1., jam=1., steam=1., beads=[])
    n = e.beats-v["start"]
    swap, answer, act = n//8%2, n//16%2, s.scene%4
    mode = (v["fire"]-1)%3 if v["fire"] else 0
    burst = min(1.,max(0.,(10.-s.since)/2))
    go = max(s.drive,burst)
    build = min(1.,max(0.,s.togo/8))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    toss = e.snap or f.pad["shovel"].pressed or s.drop
    v["snare"] = 0. if toss else v["snare"]+b
    if toss:
        v["side"] *= -1
        v["coal"] = 1. if f.pad["shovel"].pressed else .25+.75*go
    k,sn = v["kick"],v["snare"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    v["time"] += b*(.6+.52*go+.32*low)
    t = v["time"]
    want = max(float(f.pad["jam"].held),burst, .73*s.storm if v["fire"] and go>.55 else 0.)
    v["jam"] += (want-v["jam"])*(1-np.exp(-b/(.13 if want else 1.5)))
    jam = v["jam"]
    # Split doors hit the stops then rebound. The song's low end keeps
    # pressure on the grate between hits, right through the outro.
    aperture = .045+.19*low+.51*max(0.,1.-k*2.7)+.08*e.crack
    banked = bool(f.track and f.track.phrase and f.track.phrase.kind in ("intro","down"))
    if banked:
        aperture *= .61
    aperture = min(.94,max(.58*jam,aperture*(.57+.43*go))+.12*jam)
    v["gate"] += (aperture-v["gate"])*(1-np.exp(-b/(.046 if aperture>v["gate"] else .10)))
    opening = min(.96,v["gate"]*f.knob["draught"])
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,3*e.air)
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.29):
        v.update(hand=-v["hand"],note=0., pitch=h.pitch)
        v["beads"] = v["beads"][-3:]+[[0.,v["hand"],.56+.33*h.pitch]]
    syllable = max(np.exp(-v["note"]/.31),h.level)
    power = (.46+.54*go)*(.62 if banked and jam<.2 else 1.)
    # A square reflection on the back wall with black iron bars across it.
    i = v["back"]
    u = np.where(v["vertical"][i],v["y"][i],v["x"][i])
    stripe = np.sin(13*u+.4*t)>.38
    add(rgb,i,c["coal"],stripe*(abs(u)<opening)*power*(.067+.32*e.thump))
    # Each shovel arcs into the box in three clumps. A narrow front of
    # incandescent gas returns at the drop and races down the side pipes.
    i = v["flank"]
    z,x,y = v["z"][i],v["x"][i],v["y"][i]
    offset = .19*(x*v["side"]<0)+.13*(y>0)
    p = (.85-z)-2.55*sn+offset
    coals = (abs(p)<.13)|(abs(p-.37)<.077)|(abs(p-.62)<.06)
    spark = .32+.68*(v["grain"][i]>.43)
    add(rgb,i,c["flame"],coals*spark*v["coal"]*max(0.,1.2-sn))
    fireline = abs(z+.87-2.*((s.since+.22*(x<0)*swap)%1.))
    add(rgb,i,c["coal"],(fireline<.22)*jam)
    add(rgb,i,c["heat"],(fireline<.092)*burst)
    add(rgb,i,c["iron"],(y<0)*(abs(z)<.1+.31*low)*power*(.42+.51*low))
    # Clanking corners and offbeat rivets. The two doors have separate hinges.
    i = v["hinges"]
    x,y = v["x"][i],v["y"][i]
    latch = (x*y>0)==bool(swap)
    add(rgb,i,c["coal"],(~v["diag"][i])*latch*power*(.13+.71*e.thump))
    add(rgb,i,c["flame"],v["diag"][i]*(~latch)*max(hat,e.crack**1.6)*power)
    add(rgb,i,c["heat"],v["diag"][i]*latch*burst*.73)
    # The open mouth. Split the heart into two on the second release.
    # At the third the white-hot centre runs vertically up both jambs.
    i = v["face"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    upright = v["vertical"][i]
    along = np.where(upright,y,x)
    jamb = upright if mode!=2 else ~upright
    wobble = .13*np.sin(t*2.4)*(1-2*swap)*(act!=0)
    d = abs(along-wobble)
    if mode==1:
        d = abs(d-.38-.12*np.sin(1.7*t))*1.88
    if answer:
        d = np.where((x+y)>0,d*1.24,d*.86)
    door = ~jamb
    slit = d-opening
    grill = np.cos(along*(17+6*swap)+.49*np.sin(t))>.48
    blaze = np.where(z>.93,1.,.62)*power
    add(rgb,i,c["iron"],door*(slit>=.14)*grill*blaze*(y<0))
    add(rgb,i,c["coal"],door*(slit<0)*blaze*(.61+.36*low))
    add(rgb,i,c["flame"],door*(abs(slit)<.089)*blaze*(.63+.47*e.thump))
    core = d<opening*(.2+.43*jam)
    add(rgb,i,c["heat"],core*door*blaze*jam*(.53+.40*syllable))
    # Flame on the jambs has a separate tongue per rod. Snare up one
    # side, bass up the other. The draught reverses after eight bars.
    rake = (x if mode==2 else y)*(-1 if act in (2,3) else 1)
    offset = .24*np.sin(t*3.1+6*x+5*z)+.14*np.sin(19*z-t*4)
    edge = -.84+low*.77+offset+.8*jam
    tongue = edge-rake
    add(rgb,i,c["coal"],jamb*(tongue>0)*(tongue<.23+.32*low)*blaze)
    add(rgb,i,c["flame"],jamb*(abs(tongue)<.092)*blaze*(.5+.5*jam))
    slap = abs(rake+.78-2.26*sn)
    add(rgb,i,c["flame"],jamb*(slap<.25)*(x*v["side"]>0 if mode!=2 else y*v["side"]>0)*v["coal"])
    rgb *= s.light*(.19+.81*build)*(1-.24*syllable)

    # Beads cling, then accelerate. During the release the hot air turns
    # them around. Notes are separate even when two beads share a post.
    i = v["post"]
    x,y = v["x"][i],v["y"][i]
    gain = s.hero_light*(.47+.53*build)
    for bead in v["beads"]:
        bead[0] += b*(.45+.55*go)
        age,hand,high = bead
        height = high-1.19*age**2
        if jam>.52:
            height = -height
        gap = abs(y-height)
        radius = (.064+.047*max(0.,1.-age))*f.knob["beads"]
        show = x*hand>0
        rgb[i[show & (gap<radius+.055)]] *= .12
        add(rgb,i,c["salt"],show*(gap<radius)*gain*(.92+.3*syllable))
    v["beads"] = [q for q in v["beads"] if q[0]<1.32]
    v["steam"] *= np.exp(-b/1.5)
    if v["steam"]>.02:
        add(rgb,i,c["salt"],(abs(y+.82-1.46*(s.since%1.3))<.25)*v["steam"])
    rgb *= min(1.,.22+3.5*f.energy)
