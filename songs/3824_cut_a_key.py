"""The kiosk by the station. Each syllable takes another bite out of a
silver blank below a brass key. The pins in the two front posts try the
new teeth, and a brush flings cherry filings back across the bench.
On the chorus the key drives home and turns a quarter. A crack of acid
green summer opens between the doors. Later both locks turn together
and the doors concertina, throwing strips of sunlight down the sides."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "The Key", "artist": "Urban Cookie Collective", "bpm": 129.88, "seconds": 223}
SWATCHES = {"brass":"#ffa309", "steel":"#a5cdff", "cherry":"#ff183a",
            "grass":"#64f500", "sun":"#fffec1"}
KNOBS = {"bite":Knob(1,.5,1.5), "swing":Knob(1,.4,1.45)}
PADS = {"brush":Pad("fire","cherry"), "unlock":Pad("fire","grass")}


def setup(cube):
    x,y,z = cube.xyz.T
    post = np.flatnonzero(cube.posts)
    rail = np.flatnonzero(cube.rails)
    trim = np.flatnonzero(cube.corners)
    cross = abs(x[rail]) < abs(z[rail])
    front = cross & (z[rail]>0)
    top = y[rail]>0
    u = .5+.5*np.where(cross,x[rail],z[rail])
    # Six cuts of different widths and a wide uncut shoulder.
    pitch = np.array([.40,.22,.35,.14,.25,.39],np.float32)
    key = np.clip((u-.14)*7,0,5.999)
    profile = (u<.14) | (abs(key%1-.5)<pitch[key.astype(int)])
    rev = np.clip((.86-u)*7,0,5.999)
    reverse = (u>.86) | (abs(rev%1-.5)<pitch[rev.astype(int)])
    return dict(reverse=reverse,score=Score(), hero=Hero("voice",310,990), post=post, rail=rail, trim=trim,
                cross=cross, front=front, top=top, u=u, high=abs(y[rail])>1.16,
                profile=profile, grain=cube.rng.random(len(rail)),
                upright=.5+.5*y[post], right=x[post]>0, near=z[post]>0,
                handle=(abs(x[post])>1.17), diagonal=cube.diagonals[trim],
                face=z[trim]>0, left=x[trim]<0, highcorner=y[trim]>0,
                age=9., brush=9., kick=9., clap=9., turn=99., count=-1, pin=.5,
                notes=np.zeros(6,np.float32), start=0, time=0., side=0, chorus=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,990), age=9.,brush=9.,kick=9.,clap=9.,
                 count=-1,turn=99.,start=0,side=0,chorus=0)
        v["notes"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    for name in ("age","brush","kick","clap","turn"):
        v[name] += b
    if e.kick or s.drop:
        v["kick"] = 0.
    if e.snap:
        v["clap"] = 0.
        v["side"] ^= 1
    if s.drop or f.pad["unlock"].pressed:
        v.update(turn=0.,start=e.beats,count=5)
    v["notes"] *= np.exp(-b/.66)
    if h.note or (h.on and abs(h.pitch-v["pin"])>.19 and v["age"]>.31):
        v["count"] = (v["count"]+1)%6
        v["age"],v["pin"] = 0.,h.pitch
        v["notes"][v["count"]] = 1.
        if v["count"]==5:
            v["brush"] = 0.
    if f.pad["brush"].pressed:
        v["brush"] = 0.
    a = v["turn"]
    if s.drop:
        v["chorus"] = s.drops
        if f.track and f.track.phrase:
            v["chorus"] = sum(ph.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                              for k,ph in enumerate(f.track.phrases) if ph.time <= (f.track.elapsed or 0))
    block = (e.beats-v["start"])//8
    twin = v["chorus"]%2==0
    scene = (s.scene+max(0,v["chorus"]-1))%3
    openair = a<10 or (s.drops and s.storm>.63 and s.drive>.45)
    go = max(s.drive,min(1.,max(0.,10-a)))
    kick = min(1.,v["kick"]*1.63)
    clap = min(1.,v["clap"]*1.46)
    hit = np.exp(-v["age"]/.31)
    punch = min(1.,hit+.56*h.level)
    notch = max(0,v["count"])
    point = .14+(notch+.5)/7
    p,r,j = v["post"],v["rail"],v["trim"]
    y,right,near = v["upright"],v["right"],v["near"]
    u,top,front = v["u"],v["top"],v["front"]
    across = v["cross"]
    flip = bool(block%2)
    # Kick seats the lower bank of tumblers. The upper bank drops on
    # the backbeat. The pitch of the voice sets the shear line.
    line = .32+.38*v["pin"]
    cut = np.where(right ^ flip,1-line,line)
    base = cut-.39*kick
    head = cut+.40*clap
    weight = (.35+.65*go)*np.where(near,1.,.29)
    driven = (y<base)&(y>base-.22)&(near | (right ^ flip))
    returns = (y>head)&(y<head+.18)&(near | (~right ^ flip))
    brass = c["brass"]
    metal = c["steel"]
    rgb[p[driven]] = weight[driven,None]*brass
    rgb[p[returns]] = weight[returns,None]*metal
    # Floor vise jaws move independently of the pins, closing on the bass.
    jaws = abs(u-.5)
    gap = .37-.31*e.rumble
    clamp = ~top & (abs(jaws-gap)<.061+.028*go) & (front | (~across & (u>.51)))
    rgb[r[clamp]] = brass*(.44+.51*go)
    # Hinges in the lacing, with the solid bow of the key at one end.
    bow = v["face"] & (v["left"]!=flip) & v["highcorner"]
    rgb[j[bow & ~v["diagonal"]]] = brass*(.65+.26*e.thump)
    hinges = v["diagonal"] & (v["left"]==bool(v["side"])) & v["face"]
    rgb[j[hinges]] += c["cherry"]*(.29+.62*e.crack)
    if not openair or a<.7:
        # Two parallel blades. The bottom one is still smooth ahead of the wheel.
        along = 1-u if flip else u
        tooth = v["profile"] if not flip else v["reverse"]
        done = (along<point) & (v["count"]>=0)
        old = top & front & v["high"] & tooth
        copy = top & front & ~v["high"] & (~done | tooth)
        rgb[r[old]] = brass*.88
        rgb[r[copy]] = metal*.64
        # Pins retain the last few cuts.
        cells = np.clip((y*6).astype(int),0,5)
        memory = v["notes"][cells]
        hold = near & (memory>.14) & (abs((y*6)%1-.5)<.33)
        rgb[p[hold]] += c["cherry"]*memory[hold,None]*.85
        # The wheel throws filings along the rails to either side.
        grit = ~across & top & (u>1-.72*punch) & (v["grain"]<.29)
        rgb[r[grit]] += c["cherry"]*(.32+.68*punch)
        align = near & v["handle"] & (abs(y-cut)<.08+.09*h.level)
        rgb[p[align]] += metal*.68
    else:
        # The two door edges separate from the centre seam, then turn down
        # the depth rails. On the second turn the floor opens towards us too.
        swing = min(1.,(a-.7)/1.55)
        phase = a*(.5 if block%4==3 else .25)
        reach = .32+.35*e.rumble+.23*np.cos(np.pi*phase)+.19*e.thump
        if a<8:
            reach = .92-.22*np.sin(np.pi*phase)**2
        reach = min(1.15,reach*f.knob["swing"])*swing
        d = np.where(across,2*jaws,2-u)
        if twin:
            d = np.where(top,d,abs(1-d))
        if scene==2:
            d = np.where(across,abs(4*jaws-1),d)
        if block%2:
            d = np.where(top,d,abs(1.14-d))
        edge = abs(d-reach)
        leaves = (edge<.235) & (~across | front | (a<8))
        rgb[r[leaves]] = c["grass"]*(.82+.18*go)
        rgb[r[edge<.056]] = c["sun"]*.96
        # Sun falls through alternate slats. The kick lifts the louvers.
        tilt = np.where(right ^ flip,y,1-y)
        blades = (tilt*(3 if scene==1 else 2)+.59*kick+.34*np.sin(phase))%1
        lawn = (blades<.19+.10*e.rumble) & (near | (a<8))
        rgb[p[lawn]] = c["grass"]*(.76+.23*e.rumble)
        jamb = v["face"] & ((v["left"] ^ v["highcorner"])==flip)
        rgb[j[jamb | (v["face"] & (a<8) & ~v["diagonal"])]] = c["grass"]*.84
        # The song's six notches reappear in the sun on each syllable.
        echo = (abs(tilt-point)<.051+.09*punch) & near
        rgb[p[echo]] = c["sun"]*(.49+.55*punch)
    if v["brush"]<1:
        bristle = (abs(u-v["brush"])<.19)&(v["grain"]>.52)&((top & (u>.34)) | front)
        rgb[r[bristle]] += c["cherry"]*.87
    rgb *= s.light*(.24+.76*min(1.,s.togo/8))
    # One quarter turn from the top crossbar onto a post. Wards towards
    # the viewer, then sideways, so the dark cuts are visible at the catch.
    if a<2.25:
        if a<.7:
            key = top & (front | (~across & (u>1-a))) & v["profile"]
            rgb[r[key]] = metal*1.15
            rgb[j[bow]] = c["sun"]
        else:
            face = near & ((right!=flip) | twin)
            key = face & ((y>.81) | (abs((y*6)%1-.5)<.31) | v["handle"])
            rgb[p[key]] = metal*(1-.27*(a-.7))
    else:
        wheel = abs(u-(1-point if flip else point))
        focus = front & (top | (openair & bool(block%2))) & (wheel<(.063+.075*punch)*f.knob["bite"])
        rgb[r[focus]] = c["sun"]*(.74+.51*punch)*s.hero_light
        sparks = front & top & (wheel<.21) & ~focus & (v["grain"]<hit*.65)
        rgb[r[sparks]] += c["cherry"]*hit
    rgb *= min(1.,.13+3.7*f.energy)
