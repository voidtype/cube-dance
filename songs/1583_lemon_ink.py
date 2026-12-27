"""Secret Smile. A peach bulb rocks behind a letter written in lemon juice.
Lucy's voice heats a stroke of the hidden smile and the paper slowly toasts
where she's been. The first drop holds the bulb still for one bar, revealing
both dimples, then burns the smile out from its centre. Later the paper folds
back on itself and a second smile appears, first underneath, then upside down.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Secret Smile", "artist": "Technimatic/Lucy Kitchen", "bpm": 174.0, "seconds": 340}
SWATCHES = {"toast": "#a32d09", "blush": "#fc2456", "peach": "#ff8261", "lemon": "#fff78d"}
KNOBS = {"warmth": Knob(1.,.48,1.55), "memory": Knob(1.,.3,2.2)}
PADS = {"smile": Pad("fire","lemon"), "fold": Pad("toggle","blush")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    depth = cube.rails & (np.abs(z)<np.abs(x))
    # Signed distance up the two sides of the smile. The outer strips
    # curve higher than the inner ones and the corners round the bend.
    front = ~depth & (z>0)
    i = np.flatnonzero(front | (~depth & (y<0)))
    u = np.where(cube.posts,2+y,np.where(y>0,4-np.abs(x),np.abs(x)))
    u = np.where(cube.corners,np.where(y>0,3.,1.)+.5*(np.abs(x)-np.abs(y)),u)
    u = u[i].astype(np.float32)
    side = np.sign(x[i])
    nib = (np.abs(z[i])>.965) | cube.diagonals[i]
    curl = np.clip((np.abs(x[i])-.85)*1.25,0,.21)
    j = np.flatnonzero(depth)
    return dict(hero=Hero("voice",320,990), score=Score(), i=i, u=u, side=side,
                nib=nib, curl=curl, front=front[i], heat=np.zeros(len(i),np.float32),
                folds=(j,(1-z[j])*.5,np.sign(x[j]),y[j]>0),
                clock=0.,start=0, drop=0, age=99., note=9., pitch=.5, voice=0.,
                kick=9., clap=9., cheek=1, turn=1, bass=0., pen=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(clock=0.,start=0,drop=0,age=99.,note=9.,kick=9.,clap=9.,
                 pen=0.,bass=0.,hero=Hero("voice",320,990))
        v["heat"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["age"] += b
    if s.drop or f.pad["smile"].pressed:
        v.update(age=0.,start=e.beats)
        if s.drop:
            v["drop"] = s.drops
            if f.track and f.track.phrase:
                phrases = f.track.phrases
                v["drop"] = max(s.drops,sum(p.kind=="chorus" and
                    (not l or phrases[l-1].kind!="chorus") for l,p in enumerate(phrases)
                    if p.time <= (f.track.elapsed or 0)+.25*s.span))
    age,drop = v["age"],v["drop"]
    count = e.beats-v["start"]
    act = (count//32+drop)%4
    turn = 1 if count//8%2 else -1
    folded = bool(count//16%2) != f.pad["fold"].active
    hold = max(0.,min(1.,(4.3-age)*3))
    reveal = max(0.,min(1.,(10-age)*.5))
    go = max(s.drive,reveal)
    t = v["clock"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["cheek"] *= -1
    v["note"] += b
    if h.note:
        v.update(note=0.,pitch=h.pitch,turn=-v["turn"])
    v["voice"] += (h.level-v["voice"])*(1-np.exp(-b/.29))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    bass = float(v["bass"])
    voice = max(float(v["voice"]),float(np.exp(-v["note"]/.49)))
    alive = min(1.,f.energy*4+.14)
    weight = alive*s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    i,u,side,nib = v["i"],v["u"],v["side"],v["nib"]
    front = v["front"]
    # Rock left to right with the syllables. Heat lingers, but the
    # bright centre has already moved to the next bit of the letter.
    drift = np.sin(t*np.pi/(8 if go<.45 else 4))
    target = (1.45*drift*(1-voice)+v["turn"]*(.38+1.64*v["pitch"])*voice)
    v["pen"] += (target-v["pen"])*(1-np.exp(-b/.26))
    dist = np.abs(side*u-float(v["pen"]))
    if folded:
        dist = np.minimum(dist,np.abs(u-abs(float(v["pen"])))+.19)
    radius = (.61+.43*voice+.33*go)*f.knob["warmth"]
    lamp = np.clip(1-dist/radius,0,1)*front
    heat = v["heat"]
    heat *= np.exp(-b/(1.36*f.knob["memory"]))
    np.maximum(heat,lamp,out=heat)
    # Bass lifts the ends. Each kick stretches the lower lip from
    # the middle outwards, each snare snaps a dimple up one cheek.
    lift = 1.15+v["curl"]+.69*bass+.31*e.thump+.21*side*turn
    sweep = np.abs(u-min(2.35,.1+v["kick"]*2.35))
    kick = np.clip((.47-sweep)*9,0,1)*max(0.,1-v["kick"]*.83)*go
    clap = np.abs(u-(1.12+min(1.64,2.24*v["clap"])))
    dimple = (clap<.35)*(side==v["cheek"])*go*max(0.,1-v["clap"])
    # Change the penmanship every eight bars. A dotted line, two
    # curled ends, a filled lip, then a moving gap in the writing.
    ink = (u<lift) & nib
    if act==0:
        ink &= np.cos(u*11) > -.42
    elif act==1:
        ink &= u>.38+.28*drift
    elif act==2:
        ink |= (u<lift-.36) & (side==turn)
    else:
        ink &= np.abs(u-1.-.68*drift)>.32
    burnt = (heat>.16)*nib*(.28+.59*heat)
    paper = front*(burnt+ink*(.36+.54*bass)*go)
    blush = (kick+.96*dimple)*front
    if drop>=2 or act==3:
        blush += (~front)*kick*.55
    # Keep an unwritten space on the far side until the reveal.
    blank = front & (side!=v["turn"]) & (u>.52) & (u<1.32-.24*go)
    if age>8:
        paper[blank] = 0.
        lamp[blank] = 0.
        blush[blank] *= .26
    # Both ends join at once. After a bar the centre burns away
    # and the two remaining flecks rise to the eyes.
    grin = np.clip((2.21+v["curl"]-u)*12,0,1)
    if age<6:
        edge = max(0.,age-4)*1.48
        grin *= np.clip((u-edge)*12+1,0,1)
        if drop>=3:
            grin = np.maximum(grin,(u>2.72)*(u<4-edge)*.82)
        grin *= (front | (drop==2))
        paper *= (1-.86*hold)
        blush = blush*(1-.78*hold)+grin*(.27+.52*np.clip(u-.86,0,1))
        lamp = lamp*(1-hold)+grin*(.39+.22*nib)
    # Two eyes above the letter. Each vowel opens one, then both
    # blink as the hat comes through.
    eye = np.abs(u-(3.40+.27*v["pitch"]))
    wink = (side==v["turn"]) | (hold>.1)
    eyes = (eye<.16+.13*voice)*wink*front*(.34+.66*voice+.39*hold)
    eyes *= 1-.72*e.air*(side==turn)
    hot = np.clip((lamp-.42)*1.72,0,1)*(.47+.53*voice)*(1-.85*hold)
    if age>8 and go>.35:
        # A second sheet lifts away on the snare, behind the front curl.
        blush += (~front)*(np.abs(u-.47-1.62*v["clap"])<.38)*.53*go
    shade = (.58+.29*go+.27*reveal)*weight
    light = np.empty((len(i),3),np.float32)
    for a in range(3):
        light[:,a] = (paper*c["toast"][a]+blush*c["blush"][a]+
                      lamp*c["peach"][a])*shade+(hot+eyes)*c["lemon"][a]*alive*s.hero_light
    rgb[i] = light
    # The ends curl away onto the two adjacent faces.
    j,z,sign,top = v["folds"]
    reach = (.12+.32*bass+.23*e.thump+.23*reveal)*go
    curl = (z<reach) & ~top
    fleck = (np.abs(z-.94*v["clap"])<.19) & (sign==v["cheek"]) & top
    echo = (np.abs(z-.37-.22*drift)<.14) & (sign==turn) & ~top
    rgb[j] = (curl[:,None]*c["blush"]*(.63+.37*reveal)+
              fleck[:,None]*c["lemon"]*.8+echo[:,None]*c["peach"]*.56)*weight
