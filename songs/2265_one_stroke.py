"""Gypsy Woman. A lavender pencil draws the house without lifting off the
paper. Down one jamb, along the sill, up and across the roof, then the eraser
always beats it to the lintel. The organ bobs across the doorstep like a
rubber stamp. Eight quick strokes of gold finally finish the house. A singer
in a flared plum skirt leans into the doorway, changing sides on the repeat."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Gypsy Woman (La Da Dee La Da Da)", "artist": "Crystal Waters",
        "bpm": 120.37, "seconds": 225}
SWATCHES = {"pencil": "#ad64ff", "velvet": "#8b13ed", "gold": "#ffae19",
            "paper": "#fff1ad", "plum": "#ff217c"}
KNOBS = {"hem": Knob(1., .45, 1.55), "stride": Knob(1., .25, 1.35)}
PADS = {"redraw": Pad("fire", "pencil"), "curtsy": Pad("hold", "plum")}


def setup(cube):
    x, y, z = cube.xyz.T/1.3
    posts = np.flatnonzero(cube.posts & (z>0))
    sill = np.flatnonzero(cube.rails & (y<0) & (z>.79))
    floor = np.flatnonzero(cube.rails & (y<0) & (abs(x)>.79))
    roof = np.flatnonzero(cube.rails & (y>0) & (z>.79))
    # Keep the outside rails for the drawing and leave space inside for
    # the performers. Where two strokes touch, the earlier one owns the joint.
    plans = [np.full(cube.n, 10., np.float32) for _ in range(2)]
    # Unbroken Euler trail. Down, two strokes along the floor, up, over
    # the three roof beams, across the missing wall. No retraced edge.
    for mirror, line in zip((0,4), plans):
        for j,(a,b) in enumerate(((3,1),(1,5),(5,7),(7,6),(6,2),(2,3),(3,7))):
            i,d = cube.route(a^mirror,b^mirror)
            line[i] = np.minimum(line[i], j+int(j>1)+d*(2 if j==1 else 1))
    outside = (np.abs(cube.xyz)>1.24).sum(axis=1)
    pen = np.flatnonzero((plans[0]<9) & ((outside>=2) | ((outside>=1)&(z>.78)&~cube.posts&~cube.diagonals)))
    return dict(score=Score(), voice=Hero("voice",340,920), organ=Hero("stab",220,630),
                x=x, y=y, z=z, posts=posts, roof=roof, floor=floor, sill=sill,
                pen=pen, plans=[p[pen] for p in plans], corners=np.flatnonzero(cube.corners & (z>0)),
                lace=cube.diagonals, outside=outside, t=0., start=0, clock=0., bounce=9.,
                kick=9., clap=9., song=9., toe=0., count=0, side=1, bass=0., take=0)


def ink(rgb, i, colour, a):
    j = np.flatnonzero(a>.005)
    if len(j):
        rgb[i[j]] += a[j,None]*colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(start=0, clock=0., song=9., bounce=9., kick=9., clap=9.,
                 take=0, bass=0., voice=Hero("voice",340,920), organ=Hero("stab",220,630))
    h, organ = v["voice"], v["organ"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    organ.hear(f.audio,e,f.dt,s.span)
    v["t"] += b
    v["clock"] += b
    if s.drop or f.pad["redraw"].pressed:
        v.update(clock=0., start=e.beats, take=v["take"]+1)
        if s.drop and f.track and f.track.phrase:
            v["take"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.45*s.span)
    n, t = e.beats-v["start"], v["clock"]
    second = v["take"]>=2
    mirror = (n//16+int(second))%2
    stage = (s.scene+int(second))%3
    show = s.storm>.51 and s.drops>0
    debut = min(1., max(0., (12-s.since)/4))
    go = max(s.drive, debut)
    build = min(1.,max(0.,s.togo/8))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.125))
    if e.snap:
        v["side"] *= -1
    v["bounce"] += b
    if organ.note:
        v.update(bounce=0., count=v["count"]+1)
    v["song"] += b
    if h.note:
        v["song"] = 0.
    # Follow the pencil with a wedge of light. On the reprise two hands
    # start at opposite ends and meet over the singer's head.
    i = v["pen"]
    d = v["plans"][mirror]
    if show:
        cycle = t%16
        head = min(8.1, .6+cycle*1.95)
        if second:
            d = 2*np.minimum(d,8-d)
        if cycle>12:
            head = 8.1-(cycle-12)*1.92
    else:
        cycle = t%16
        head = min(6.96, .35+.60*cycle, .35+(16-cycle)*2.0)
    line = c["gold"] if show else c["pencil"]
    drawn = (d<head)*np.where(v["z"][i]>.78, 1., .64)
    if show and stage==2 and not debut:
        drawn *= (abs(d-4)>.33+.95*e.crack)
    ink(rgb,i,line, drawn*(.48+.26*go+.32*debut))
    ink(rgb,i,c["paper"], (abs(d-head)<.23)*.94)
    # Two shoes pound the side floorboards. Alternating corner cross
    # hatching is the clap, with hat marks cut out of the topmost stroke.
    i = v["floor"]
    reach = 1.02-2.7*v["kick"]
    step = (abs(v["z"][i]-reach)<.31)*np.where((v["x"][i]>0)==bool(n%2),1.,.44)
    ink(rgb,i,c["plum"],step*go*(v["z"][i]>.09))
    i = v["corners"]
    x,y = v["x"][i],v["y"][i]
    cross = np.sign(x*y)==v["side"] if n//8%2 else y>0
    chalk = max(0.,1-1.7*v["clap"])
    ink(rgb,i,c["paper"],cross*v["lace"][i]*go*chalk)
    if debut:
        ink(rgb,i,c["gold"],v["lace"][i]*debut*.82)
    i = v["roof"]
    keys = v["x"][i]*(4 if stage==1 else 6)
    ink(rgb,i,c["plum"],(abs(keys-np.rint(keys))<.18)*min(1.,2*e.air)*go)
    # A bouncing organ chord leaves two short prints either side of its foot.
    i = v["sill"]
    shoe = abs(v["x"][i] - (.65-1.6*min(v["kick"],.75))*(1 if n%2 else -1))
    stamp = (shoe<.24)*go*min(1.,max(0.,(.86-v["kick"])*4))
    rgb[i] *= (1-.92*stamp)[:,None]
    ink(rgb,i,c["plum"],stamp)
    stride = (.56,.17,-.34,-.58,-.13,.29)[v["count"]%6]*(-1 if mirror else 1)
    v["toe"] += (stride*f.knob["stride"]-v["toe"])*(1-np.exp(-b/.072))
    dist = abs(v["x"][i]-v["toe"])
    hop = min(1.,1.7*v["bounce"])
    spread = .16+.13*4*hop*(1-hop)
    rgb[i] *= np.where(dist<spread+.10,.18,1.)[:,None]
    ink(rgb,i,c["velvet"],(dist<spread+.10)*(.32+.42*go))
    ink(rgb,i,c["paper"],((dist<.14)|(abs(dist-spread)<.05))*(.46+.54*max(organ.level,1-hop)))
    # Bass gathers the curtains from above, exposing the two front jambs.
    i = v["posts"]
    y, x = v["y"][i],v["x"][i]
    edge = .69-.87*v["bass"]+.14*np.sign(x)*np.sin(.79*t)
    ink(rgb,i,c["velvet"],(y>edge)*(.36+.51*go))
    ink(rgb,i,c["plum"],(abs(y-edge)<.06)*go)
    rgb *= s.light*(.19+.81*build)*(1-.21*h.shine)

    # The soprano steps out. A round head clear of the shoulders, a
    # narrow waist, then a dress that spreads across all the strands.
    voice = max(h.level, np.exp(-v["song"]/.43))
    side = -1 if bool(mirror) ^ bool(n//8%2) else 1
    sway = .14*np.sin(v["t"]*1.57)+.19*(h.pitch-.5)-.21*f.pad["curtsy"].held
    height = y-sway
    here = x*side>0
    if show and second and (stage==1 or debut>.01):
        here = np.ones_like(here)
        height = y-sway*np.sign(x)
    shoulder = (height<.22)&(height>-.19)&((v["outside"][i]<2)|(height>.09))
    skirt = (height<-.21)&(height>-.21-f.knob["hem"]*(.29+.19*voice+.18*e.thump))
    head = abs(height-.46)<.125+.045*voice
    # Only her hat and a ribbon are visible through the unfinished door.
    if not show:
        shoulder = abs(height-.13)<.052
        skirt = (height<-.24)&(height>-.49)&(v["outside"][i]==2)
        head = abs(height-.30)<.075+.07*voice
    opacity = (.58+.42*voice) if show else (.2+.65*voice)
    lamp = here*s.hero_light*opacity
    rgb[i] *= (1-(.86 if show else .46)*here*(height<.67)*(height>-.76))[:,None]
    ink(rgb,i,c["plum"],(shoulder | skirt)*lamp)
    ink(rgb,i,c["paper"],(head | (skirt & (height<-.45-.12*voice)))*lamp)
    rgb *= min(1., .19+3*f.energy)
