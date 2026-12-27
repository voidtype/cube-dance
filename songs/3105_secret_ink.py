"""The Secret. Six signs pricked into the crown and temples, one puncture per hat.
A rough crop grows over the blue writing. Two amber searchlights pass across
the courier as his feet cross the floor. A silver razor clears a path from the
forehead to the nape on the drop. The hidden orders spread in electric blue.
On the return the cut travels up from both temples and the signs exchange sides.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Secret", "artist": "NC-17/Nusense", "bpm": 175.0, "seconds": 311}
SWATCHES = {"clay": "#d85b24", "torch": "#ffb839", "ink": "#123bff",
            "revolt": "#008aff", "razor": "#bbfaff"}
KNOBS = {"bristles": Knob(1, 0, 1.6), "nib": Knob(1, .55, 1.45)}
PADS = {"shave": Pad("fire", "razor"), "guards": Pad("hold", "torch")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Unroll the brow and both temples into six fields, from ear to ear.
    depth = cube.rails & (abs(z) < abs(x))
    head = ~(depth | (cube.rails & (y < 0)))
    i = np.flatnonzero(head)
    u = np.where(cube.posts | (cube.corners & (y < 0)), 2-y, abs(x))
    u = np.where(cube.corners & (y > 0), 1+(abs(x)-y)*.53, u)
    u = np.clip(u[i], .001, 2.999)
    l = np.where(x[i] > 0, 3+u, 3-u)
    field = l.astype(int)
    # The order of the long and short strokes makes each sign different.
    code = np.array([[1,0,1],[0,1,0],[1,1,0],[0,0,1],[1,0,0],[0,1,1]])
    q = (l-field)*3
    stroke = q.astype(int)
    floor = np.flatnonzero(cube.rails & (y < 0))
    d = np.flatnonzero(depth & (y > 0))
    return dict(score=Score(), hero=Hero("lead", 290, 530),
                head=i, u=u, side=np.sign(x[i]), front=z[i]>0, field=field,
                part=stroke, within=(q-stroke-.5).astype(np.float32),
                long=code[field,stroke], grain=cube.rng.random(len(i)).astype(np.float32),
                floor=floor, road=np.where(depth, (2-z)*np.sign(x), x)[floor],
                near=z[floor]>-.8, depth=d, back=1-z[d], 
                t=0., start=0, needle=0, written=0, cut=99., step=0,
                kick=9., snap=9., hat=9., air=0., turn=0, bass=0., slide=0.,
                lit=np.zeros(6, np.float32), drops=0)


def put(rgb, ix, col, strength):
    j = np.flatnonzero(strength > .01)
    rgb[ix[j]] += col * strength[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(t=0., start=0, written=0, needle=0, cut=99., step=0, hat=9.,
                 kick=9., snap=9., drops=0, turn=0, slide=0., bass=0., air=0.,
                 hero=Hero("lead", 290, 530))
        v["lit"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    if s.drop:
        v.update(start=e.beats, drops=s.drops, written=18, step=0)
        tr = f.track
        if tr and tr.phrase:
            v["drops"] = sum(p.kind == "chorus" and (not j or tr.phrases[j-1].kind != "chorus")
                             for j,p in enumerate(tr.phrases) if p.time <= (tr.elapsed or 0)+.15*s.span)
    v["cut"] = 0. if s.drop or f.pad["shave"].pressed else v["cut"]+b
    n = e.beats-v["start"]
    second = v["drops"]%2 == 0 and v["drops"]>0
    act = (n//32 + v["drops"])%4
    flip = n//8%2
    age = v["cut"]
    burst = min(1., max(0., (11-s.since)/3))
    drive = max(s.drive, burst)
    rebellion = max(burst, min(1.,s.storm*1.3) if s.drops else 0.)
    if e.kick or s.drop:
        v["step"] += 1
        v["kick"] = 0.
    else:
        v["kick"] += b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["hat"] += b
    air = f.audio.treble
    if v["hat"]>.23 and (air > v["air"]*1.22+.025 or e.snap):
        v["hat"] = 0.
        v["written"] = min(18,v["written"]+1)
        v["needle"] = (v["needle"]+1)%18
    v["air"] += (air-v["air"])*(1-np.exp(-b/.24))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    bass, k, snap = v["bass"], v["kick"], v["snap"]
    v["lit"] *= np.exp(-b/.66)
    if h.note:
        v["turn"] = (v["turn"]+1)%2
        j = min(2, int(h.pitch*3))
        v["lit"][j if v["turn"] else 5-j] = 1.
    # The floor advances a footprint with a separate heel and toe on each kick.
    i = v["floor"]
    stride = (v["step"]%8)*.62-2.17
    d = abs(v["road"]-stride)
    if n//16%2 or burst:
        d = np.minimum(d, abs(v["road"]+stride))
    foot = ((d<.41) & (abs(d-.21)>.05))*np.where(v["near"],1.,.3)
    put(rgb,i,c["torch"] if not second else c["revolt"], foot*(.35+.65*e.thump))
    wave = np.abs(abs(v["road"])-min(3., k*3.5))
    put(rgb,i,c["ink"] if s.drops else c["clay"], (wave<.44)*drive*max(0.,1.25-k))
    # The two guard torches stop at the hairline, then turn back.
    i, u, side = v["head"], v["u"], v["side"]
    t = v["t"]
    front = v["front"]
    strength = np.where(front,1.,drive*(.32*burst*(side==1-2*flip)+.018)).astype(np.float32)
    guard = np.clip(1.35*np.cos(t*np.pi/6 + side*1.3),-1,1)
    spot = abs(u-(1.48+1.22*guard))
    search = 1. if f.pad["guards"].held else (1-rebellion)
    put(rgb,i,c["torch"], np.clip((.31-spot)*7,0,1)*search*strength*(.54+.4*e.thump))
    # Stubble occludes the skin and writing together. The blade removes it in one pass.
    hair = min(1., max(0., (24-s.togo)/16), 1-rebellion)
    hair = max(hair, .46*(1-rebellion)*min(1.,t/24))
    shaved = (1.1*u if second else np.where(front, .40*u, 2+.16*u))
    blade = age*1.85-shaved
    bare = (v["grain"] > hair*f.knob["bristles"]) | ((age<8)&(blade>-.1))
    brow = u < 1.17+.2*bass
    put(rgb,i,c["clay"], brow*bare*strength*(.43+.21*bass)*(1-rebellion))
    written = v["written"]
    field = v["field"]
    # Bass stretches each dash. Alternate blocks reverse the reading order.
    v["slide"] += ((.13*bass*(1-2*flip) if act in (1,3) else 0)-v["slide"])*(1-np.exp(-b/.18))
    gap = abs(v["within"]-v["slide"]*side)
    ink = gap < (.075+.093*bass+.14*v["long"]+.025*burst)*f.knob["nib"]
    line = field*3+v["part"]
    visible = (line<written) | (age<8) | (rebellion>.45)
    order = 5-field if second ^ bool(flip) else field
    accent = (order == n%6) | ((order == 5-n%6) & (act==2))
    marks = ink*bare*visible*strength
    if age<2.2:
        marks *= np.where(blade>-.1, 1., .035)
    if act == 3 and age>8:
        marks *= np.where((field+flip)%2==0, 1., .05)
    put(rgb,i,c["ink"], marks*(.59+.36*drive))
    put(rgb,i,c["revolt"], marks*(.07+.52*accent+.3*burst+.14*bass))
    # Each snare strips a band down the temples, or back up in the reply.
    sweep = abs((3-u if flip else u)-snap*3.25)
    put(rgb,i,c["revolt"], (sweep<.31)*strength*drive*.88)
    put(rgb,i,c["razor"], (sweep<.105)*strength*drive*.68)
    if age<2.2:
        put(rgb,i,c["razor"], (abs(blade)<.19)*strength)
    # The message leaks along the top spars behind the advancing blade.
    j, back = v["depth"], v["back"]
    ripple = abs(back*2.5-k*2)
    trail = abs(ripple-np.rint(ripple)) < .09+.1*bass
    put(rgb,j,c["ink"], trail*(.22+.77*drive)*(back<age*1.85))
    put(rgb,j,c["razor"], (abs(back-age*1.85)<.25)*.94)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # A clear tone strikes one complete sign, the hats prick individual dots.
    hit = v["lit"][order]
    put(rgb,i,c["razor"], (gap<.26)*hit*front*s.hero_light)
    put(rgb,i,c["razor"], (line==v["needle"])*(gap<.26)*front*np.exp(-v["hat"]/.29)*s.hero_light)
    rgb *= min(1.,.19+3*f.energy)
