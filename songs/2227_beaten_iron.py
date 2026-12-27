"""Buffalo Soldier. A red shackle curled round the foot of a post is
hammered open on the offbeats. The singer draws a gold edge out of it.
On the chorus the iron swings overhead as a sabre, red and green pennants
flying behind the guard. The return stroke comes from the other side,
then two blades salute across the front."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Buffalo Soldier", "artist": "Bob Marley & The Wailers", "bpm": 124.04, "seconds": 258}
SWATCHES = {"iron": "#ae1c02", "red": "#ed2804", "gold": "#ffac0d",
            "edge": "#fff1a0", "green": "#03c444"}
KNOBS = {"swing": Knob(1,.35,1.46), "pennants": Knob(1,.34,1.64)}
PADS = {"hammer": Pad("fire","edge"), "salute": Pad("fire","gold")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Unfold the front into a path. Zero is the left foot, two the
    # right foot, four the high right corner and six the high left.
    p = np.where(abs(x)>abs(y), np.where(x>0,3+y,7-y),np.where(y<0,1+x,5-x))
    front = np.flatnonzero(z>.76)
    side = np.flatnonzero((abs(x)>.75)&(abs(y)>.75)&(abs(z)<.77))
    post = np.flatnonzero(cube.posts)
    sole = np.flatnonzero((y<-.76)&~cube.posts)
    return dict(score=Score(),hero=Hero("voice",375,930), x=x,y=y,z=z,
                front=front,p=p[front],side=side,post=post,sole=sole,
                along=np.where(abs(x)<abs(z),x,z)[sole], grain=cube.rng.random(cube.n).astype(np.float32),
                swing=0., sparks=9., boot=9., clap=9., note=9., age=99., pitch=.45, reply=1, start=0, beat=0., bass=0., work=0.,
                steps=0, turn=0, clock=0., raised=0., hat=False)


def mark(rgb,i,tone,amount):
    lit = np.flatnonzero(amount>.01)
    rgb[i[lit]] += tone*amount[lit,None]


def stroke(u,centre):
    return (u-centre+4)%8-4


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",375,930), sparks=9.,boot=9.,clap=9.,note=9.,age=99.,
                 start=0,beat=0.,work=0.,steps=0,turn=0,raised=0.,hat=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    if s.drop or f.pad["salute"].pressed:
        v.update(age=0.,turn=s.drops if s.drop else v["turn"]+1,start=e.beats,steps=0)
        # Count contiguous choruses as one, including any before a cue.
        if s.drop and f.track and getattr(f.track,"phrases",None):
            v["turn"] = max(s.drops, sum(
                p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+b*s.span))
    age = v["age"]
    v["age"] += b
    n = e.beats-v["start"]
    flip, pair, act = n//8%2,n//16%2,n//32%4
    fan = max(0.,min(1.,(11-age)/3))
    drive = max(fan,s.drive)
    v["clock"] += b
    t = v["clock"]
    v["beat"] = 0. if e.beat else v["beat"]+b
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["beat"]%1
    v["boot"] = 0. if e.kick or s.drop else v["boot"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["note"] += b
    v["sparks"] += b
    if h.note or (h.on and v["note"]>.34 and abs(v["pitch"]-h.pitch)>.16):
        v.update(note=0.,reply=-v["reply"],pitch=h.pitch)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    low,kick,clap = v["bass"],v["boot"],v["clap"]
    # Offbeat guitar chops. The hammer waits for energy in the upper mids.
    up = .34<phase<.77 and max(e.air,e.voice)>.085
    if (up and not v["hat"] and v["sparks"]>.55) or f.pad["hammer"].pressed:
        v["steps"] += 1
        v["sparks"] = 0.
    v["hat"] = up
    spark = v["sparks"]
    if n%32==0 and e.beat and s.togo>16:
        v["steps"] = 0
    goal = min(1.,v["steps"]/21)
    if s.togo<16:
        goal = max(goal,1-s.togo/16)
    v["work"] += (goal-v["work"])*(1-np.exp(-b/.24))
    work = v["work"]
    want = fan or (s.drops and s.storm>.69 and s.drive>.35)
    v["raised"] += (float(bool(want))-v["raised"])*(1-np.exp(-b/(.15 if want else 1.4)))
    raised = v["raised"]
    voice = max(h.level*.8,np.exp(-v["note"]/.46))
    v["swing"] += (v["pitch"]-v["swing"])*(1-np.exp(-b/.24))
    x,y,z = v["x"],v["y"],v["z"]

    # The forge. The bass fattens a bank of hot coals under each
    # end of the bar. A foot stamp drives two red shocks apart.
    i,q = v["sole"],v["along"]
    near = np.where(z[i]>.6,1.,np.where(z[i]<-.6,.10,.46))
    coal = np.cos(8*q+2.1*np.sin(1.57*t)+3.1*low)
    mark(rgb,i,c["iron"],(coal>.79-.64*low)*near*(.56+.59*drive))
    ring = abs(abs(q-.26*v["reply"]*(act==2))-1.46*kick)
    mark(rgb,i,c["red"],(ring<.20)*near*drive*max(0.,1.14-kick))
    i = v["post"]
    step = abs(y[i]+.9-1.72*kick)
    mark(rgb,i,c["red"],(step<.23)*max(0.,1.1-kick)*drive*np.where(z[i]>0,1.,.18))
    # Rimshot throws flecks up one shoulder. The other shoulder answers.
    arm = (x[i]>0)==bool((n//2+flip)%2)
    jump = y[i]+.84-2.24*clap+.53*clap**2
    flake = (abs(jump)<.29)*(z[i]>0)*arm*(v["grain"][i]>.29)
    mark(rgb,i,c["gold"],flake*max(0.,1.17-.99*clap)*drive)
    i = v["side"]
    blow = abs(z[i]-.91+2.45*spark)
    mark(rgb,i,c["gold"],(blow<.21)*(y[i]<0)*(.31+.54*drive))
    # Folded cloth is tied at the high corners. The snare unfurls it.
    flutter = .22*np.sin(3*t+5*z[i]+1.6*x[i])
    length = (.27+.72*raised+.54*e.crack)*f.knob["pennants"]
    flag = (1-z[i]+flutter<length)*(y[i]>0)
    mark(rgb,i,c["red"],flag*(x[i]<0)*(.53+.34*drive))
    mark(rgb,i,c["green"],flag*(x[i]>0)*(.55+.36*drive))

    i,u = v["front"],v["p"]
    reverse = (act%2==1) if raised<.5 else (v["turn"]%2==0)
    if reverse:
        u = 2-u
    if raised<.99:
        # The opening leaves one arm on the post and lays the other
        # along the floor. Each blow exposes a new bit of yellow edge.
        mid = .09+work*.91
        d = stroke(u,mid)
        radius = .55+.37*work+.15*low
        gap = .05+.17*(1-work)
        body = (abs(d)<radius)&(abs(d)>.045+.12*(1-work))
        mark(rgb,i,c["red"],body*(1-raised)*(.64+.33*low))
        spot = abs(d-radius+.10)
        mark(rgb,i,c["edge"],(spot<.15)*(1-raised)*max(0.,1.1-1.8*spark))
        mark(rgb,i,c["gold"],(abs(d+radius-gap)<.16)*(1-raised)*(.48+.39*voice))
        # The answering shackle opens downwards from the other end.
        mate = stroke(u,3.71-.77*work)
        rib = (abs(mate)<.34+.31*drive)&(abs(mate)>.14)
        mark(rgb,i,c["green"],rib*(1-raised)*(.47+.36*drive))
        if pair:
            mark(rgb,i,c["iron"],(abs(stroke(u,6+.46*low))<.43)*drive*(1-raised))
    # A salute, up from the foot and through the top corner.
    # The vocal bends the stroke, then the guard swings back on the kick.
    if raised>.01:
        arc = min(1.,age/1.6)
        lift = 1-(1-arc)**3
        sway = np.sin(1.57*t if pair else .785*t)
        move = (.78*sway+.58*(v["swing"]-.5)+.37*e.thump)*f.knob["swing"]
        centre = .97+3.83*lift+lift*move
        if act in (1,3):
            centre += .92*lift*np.sin(.3927*t)
        two = v["turn"]>=3 or act==3
        if two:
            centre = 1.3+2.52*lift+.57*move*lift
        for j in range(2 if two else 1):
            a = u if not j else 2-u
            d = stroke(a,centre+.15*j)
            length = (.54+.16*fan+.19*low if two else .82+.34*fan+.29*low)
            power = raised*(1.-.23*j)
            mark(rgb,i,c["gold"],(abs(d)<length)*power*(.65+.28*fan))
            mark(rgb,i,c["edge"],(abs(d-length+.12)<.16)*power*(.54+.49*voice))
            guard = d+length+.16
            mark(rgb,i,c["edge"],(abs(guard)<.094)*power)
            cloth = -guard+.08*np.sin(4*t+6*u)
            reach = f.knob['pennants']*(.84+.59*low+.34*e.crack)*(.73 if two else 1.)
            mark(rgb,i,c["green"],(cloth>.12)*(cloth<reach*.58)*power)
            mark(rgb,i,c["red"],(cloth>reach*.64)*(cloth<reach)*power)
    rgb *= s.light*(.25+.75*min(1.,max(0.,s.togo/8)))
    # The bright cutting edge sings. High syllables jump to the high
    # corner, and the next starts on the other end of the blade.
    tip = (centre+v["reply"]*(.62+.34*v["pitch"]) if raised>.5 else
           5+.75*v["reply"]*(.37+v["pitch"]))
    line = abs(stroke(u,tip))
    mark(rgb,i,c["gold"],(line<.29+.26*voice)*(.42+.51*voice)*s.hero_light)
    mark(rgb,i,c["edge"],(line<.15)*voice*s.hero_light)
    if raised>.5 and two:
        mirror = abs(stroke(2-u,tip))
        mark(rgb,i,c["edge"],(mirror<.18)*voice*raised*s.hero_light)
    rgb *= min(1.,.16+3.5*f.energy)
