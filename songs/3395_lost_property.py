"""We Found Love in the lost property office. A scarlet left glove and a yellow
right walk on their fingers along the front of the shelves, one step per syllable.
They play statues in the torchlight, then meet at the top right. Their first clap
throws the drawers out. Hats bounce off the floor, a brass slide shoots out and
the two hands start a clapping game that turns upside down in the last refrain."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "We Found Love", "artist": "Rihanna, Calvin Harris", "bpm": 128.0, "seconds": 215}
SWATCHES = {"left": "#ff1034", "right": "#ffbf03", "thread": "#fff0bb",
            "shelf": "#369885", "torch": "#b9ffea", "felt": "#0cb7a0"}
KNOBS = {"stride": Knob(1, .35, 1.75), "fingers": Knob(1, .55, 1.5)}
PADS = {"clap": Pad("fire", "thread"), "torch": Pad("hold", "torch")}


def setup(cube):
    p = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    d = np.maximum(np.abs(x), np.abs(y))
    u, v = x/d, y/d
    # Unroll the front frame from top left. A finger can turn a corner.
    along = np.where(v >= abs(u), 1+u, np.where(u >= abs(v), 3-v,
                     np.where(-v >= abs(u), 5-u, 7+v))) * .5
    front = np.flatnonzero(z > .79)
    sides = np.flatnonzero(cube.rails & (abs(x) > abs(z)))
    rear = np.flatnonzero((z < -.79) & (cube.posts | cube.corners))
    floor = np.flatnonzero(cube.rails & (y < 0) & (abs(z) >= abs(x)))
    return dict(score=Score(), hero=Hero("voice", 390, 1130), face=front,
                u=along[front].astype(np.float32), lane=p.lane[front].astype(np.float32),
                shelf=sides, depth=(z[sides]+1)*.5, high=y[sides]>0, right=x[sides]>0,
                rear=rear, row=(y[rear]+1)*2, floor=floor, x=x[floor], z=z[floor],
                tick=0., step=0., target=0., note=9., count=0, kick=9., clap=9.,
                joint=1., source=1., opened=0, start=0, game=False, low=0.)


def paint(rgb, i, tone, amount):
    j = np.flatnonzero(amount > .01)
    rgb[i[j]] += tone * amount[j, None]


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",390,1130), tick=0., step=0., target=0., count=0,
                 note=9., kick=9., clap=9., opened=0, start=0, game=False, low=0., joint=1.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    a["tick"] += b
    t = a["tick"]
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-b/.14))
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["clap"] += b
    a["note"] += b
    # The final return of the full beat is labelled outro on this deck.
    last = bool(f.track and f.track.phrase and f.track.phrase.kind == "outro")
    game = (s.storm > .62 and s.drops > 0) or (last and s.drive > .55)
    if s.drop or (game and not a["game"]):
        a.update(start=e.beats, opened=0, joint=3. if last else 1.)
    n = e.beats-a["start"]
    act = (n//32 + 2*last)%3
    flip = n//8%2
    strong = max(s.drive, float(s.since<9))
    torch = f.pad["torch"].held or (not game and n%16 in (13,14) and s.togo>12)
    if h.note:
        a["note"], a["count"] = 0., a["count"]+1
        if not torch:
            a["target"] += (.11+.16*h.pitch)*f.knob["stride"]
    a["step"] += (a["target"]-a["step"])*(1-np.exp(-b/.15))
    # Clap at a new rendezvous. Elastic recoil along the two adjoining rails.
    if s.drop or f.pad["clap"].pressed or (game and not a["game"]) or (e.snap and a["clap"] > .8):
        a["clap"] = 0.
        a["opened"] = min(4,a["opened"]+1) if game else 1
        a["source"] = a["joint"]
    a["game"] = game
    k, slap, low = a["kick"], a["clap"], a["low"]
    hit = max(h.level, np.exp(-a["note"]/.40))
    burst = max(0., min(1.,(10-s.since)/2))
    shade = min(1., .24 + .76*s.togo/8)
    drive = .24+.76*strong
    # The drawers slide towards the crowd on the bass, with loose brass handles.
    i, u = a["shelf"], a["depth"]
    which = a["right"]*2 + a["high"]*1
    free = (which+flip+2*act)%4 < a["opened"]
    reach = .19+.40*low+.10*np.sin(t*1.57+which*2.1)
    if game:
        reach += free*(.18+.15*np.cos(3.14*t+which))
    edge = .94-reach
    wood = (u>edge) & (u<edge+.155+.075*low)
    paint(rgb,i,c["shelf"], wood*((.22+.60*drive)*min(1.,.26+t/16)))
    paint(rgb,i,c["right"], (abs(u-edge)<.037)*(.40+.45*low)*drive)
    if slap < 1.1:
        slide = abs(u-(.12+.72*np.sin(2.9*slap)))
        paint(rgb,i,c["torch"], (slide<.12)*drive*(1-slap/1.1)*(.42+.24*free))
    if game:
        paint(rgb,i,c["left"], (abs(u-.78+.40*e.thump)<.105)*free*.84)
    # Four shelf heights. A new drawer flies open every clap.
    i, y = a["rear"], a["row"]
    slot = np.floor(y)
    width = .12+.11*low+.10*game
    paint(rgb,i,c["shelf"], (abs(y%1-.5)<width*.5)*(.39+.4*drive))
    if game:
        paint(rgb,i,c["right"], (slot<a["opened"])*(abs(y%1-.18)<.13)*(.5+.28*e.air))
    # The kick flips two bowler hats brim first, apart and back.
    i = a["floor"]
    gap = abs(abs(a["x"])-(.18+.4*min(1.,k*1.65)+.09*low))
    brim = np.maximum((gap<.21)*.37, (gap<.15)*(.56+.44*e.thump))
    paint(rgb,i,c["felt"], brim*drive*np.where(a["z"]>0,1.,.44))
    paint(rgb,i,c["torch"], (gap<.09)*e.thump*strong)
    rgb *= s.light*shade*(1-.23*hit)*(1+.38*burst)

    i, u = a["face"], a["u"]
    if game:
        joint = (1, .5, 3, 2.5)[(n//4 + 2*last)%4] if act != 1 else (n//2+.5)%4
        space = (.12+.47*(1-np.exp(-slap*4))+.14*e.thump)*min(1.,slap*5)
    else:
        gather = min(1.,s.togo/16)
        joint = a["step"]+.19*np.sin(t*.36)
        if gather < 1.:
            joint = a["joint"] + ((1.-a["joint"]+2)%4-2)*min(1.,.30/max(.1,s.togo))
        space = gather*(.85+.34*np.cos(a["step"]*2.6)+.12*low)
    a["joint"] += ((joint-a["joint"]+2)%4-2)*(1-np.exp(-b/.24))
    centre = a["joint"]
    if torch:
        beam = abs((u-t*.63+2)%4-2)
        paint(rgb,i,c["torch"], np.clip((.33-beam)*6,0,1)*.78)
    if slap < 1.35:
        ring = abs((u-a["source"]+2)%4-2)
        trail = ring-1.58*slap
        paint(rgb,i,c["torch"], (abs(trail)<.12+.15*burst)*(.66-.39*slap)*drive)
    # Finger strips lead a solid palm and double striped cuff. The sung note
    # stretches just one hand, then the other answers in the opposite colour.
    lane = a["lane"]
    for j, name in enumerate(("left","right")):
        answer = a["count"]%2 == j
        power = hit if answer else .28*h.shine
        dist = ((u-centre)*(2*j-1)-space+2)%4-2
        finger = (.115+.105*lane+.115*power)*f.knob["fingers"]
        length = .29+.11*game+.06*low
        cuff = dist-length
        hand = ((dist > -finger)&(dist < length)) | ((cuff>.048)&(cuff<.134))
        seam = ((cuff>.065)&(cuff<.092)) | ((dist+finger<.061)&(dist+finger>0))
        level = (.69+.19*game+.26*power)*s.hero_light*(.54+.46*shade)
        rgb[i[hand]] *= .13
        paint(rgb,i,c[name], hand*level)
        paint(rgb,i,c["thread"], seam*(.32+.68*power)*level)
    if game and slap < 1.5:
        # A print of the clap rebounds at the far side of the front frame.
        echo = abs((u-a["source"])%4-2)
        gap = abs(echo-.55*slap)
        paint(rgb,i,c["felt"], (gap<.19)*(.90-.47*slap)*s.light)
        paint(rgb,i,c["thread"], (echo<.12)*np.exp(-slap/.38)*.62*s.light)
    rgb *= min(1.,.16+3*f.energy)
