"""Five kids play a clapping game around the front square. Tomato, lime,
milk, sky and a black pair with bright piping clap together, left, together,
right. Each syllable picks out a kid. The last one misses and everyone hangs.
On the drop they double up, stamping stars where palms meet. The next round
has them cross hands and the last round sends the stars out behind them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "D.A.N.C.E - MSTRKRFT Remix", "artist": "Justice", "bpm": 130.0, "seconds": 236}
SWATCHES = {"tomato": "#ff3017", "lime": "#b3ff10", "milk": "#fff5da",
            "sky": "#09baff", "piping": "#9873ff"}
KNOBS = {"Mitts": Knob(1., .68, 1.38), "Reach": Knob(1., .55, 1.22)}
PADS = {"High five": Pad("fire", "milk"), "Cross hands": Pad("toggle", "lime")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Five equal playground places, starting at the middle of the top bar.
    u = np.where(abs(x)>abs(y), np.where(x>0, 2-y, 6+y), np.where(y>0,x,4-x))
    u = (u * .625) % 5
    depth = cube.rails & (abs(x)>abs(z))
    face = np.flatnonzero((z>0) & ~depth)
    back = np.flatnonzero((z<0) & ~depth)
    bridge = np.flatnonzero(depth)
    return dict(score=Score(), hero=Hero("voice",365,900), face=face, back=back,
                u=u[face], echo=u[back], z=z[bridge], bridge=bridge,
                hand=(x[bridge]*y[bridge]>0), finger=cube.diagonals[face],
                turn=0., round_no=0, call=0, singers=np.zeros(5,np.float32), age=0., start=0,
                slap=9., stomp=9., extra=9., stars=np.zeros(10,np.float32), slot=-1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",365,900), turn=0., round_no=0, age=0., start=0, slot=-1,
                 slap=9., stomp=9., extra=9., call=0)
        for key in ("stars","singers"):
            v[key].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,age=0.,slot=-1,turn=0.)
        v["stars"].fill(0)
        v["round_no"] = s.drops
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["round_no"] = max(s.drops, sum(p.kind=="chorus" and
                (not j or seq[j-1].kind!="chorus") for j,p in enumerate(seq)
                if p.time <= (f.track.elapsed or 0)+.2*s.span))
    game = v["round_no"]
    v["age"] = 0. if e.beat else v["age"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["stomp"] = 0. if e.kick or s.drop else v["stomp"]+b
    v["extra"] = 0. if f.pad["High five"].pressed else v["extra"]+b
    n = e.beats-v["start"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["age"]%1
    launch = np.clip((11-s.since)/3,0,1)
    drive = max(launch,s.drive)
    fast = s.drops and s.storm>.58 and drive>.46
    cross = (game==2 or n//16%2==1) != f.pad["Cross hands"].active
    speed = 2 if fast else 1
    play = (n+phase)*speed
    step = int(play)
    # The last round skips the home clap. First left, then right.
    pattern = (1,-1,1,0) if game>=3 and n%8>=4 else (0,-1,0,1)
    side = pattern[round(play)%4]*(-1 if n//8%2 else 1)
    target = (n//8)*.5 * (-1 if game==2 else 1)
    if game>=3:
        target += .6*np.sin((n+phase)*np.pi/4)
    v["turn"] += (target-v["turn"])*(1-np.exp(-b/.32))
    missed = s.togo < 1.65
    clench = max(0.,1-2.2*abs(play-round(play)))**.7
    if missed:
        clench,side = .38,-1
    elif v["extra"]<.55:
        clench,side = 1.,1
    v["singers"] *= np.exp(-b/.69)
    if h.note:
        v["call"] = (v["call"]+1+int(3*h.pitch))%5
        v["singers"][v["call"]] = 1.
    v["stars"] *= np.exp(-b/.36)
    if step!=v["slot"] or e.snap or v["extra"]==0:
        v["slot"] = step
        if fast or e.snap or v["extra"]==0:
            v["stars"][int(bool(side))::2] = 1. if e.snap or launch or v["extra"]==0 else .64

    palette = np.array([c[k] for k in ("tomato","lime","milk","sky","piping")])
    # A kick stamps on the four floor/ceiling depth beams. A clap answers
    # from the opposite end, forked into two bands on the last chorus.
    z,diag = v["z"],v["hand"]
    front = 1.15-2.45*min(1.,v["stomp"]*1.23)
    stomp = (abs(z-front)<.21+.21*e.rumble)*max(0.,1-v["stomp"]*.94)
    d = z+1.-2.64*min(1.,v["slap"]*1.42)
    snap = ((abs(d)<.24) | ((game>=3)&(abs(d+.58)<.15)))*max(0.,1-v["slap"])
    hat = e.air*max(0.,1-abs(phase-.52)*5)*(np.cos(13*z)>.56)
    rgb[v["bridge"]] += drive*((stomp*(.5+.5*diag))[:,None]*c["tomato"]+
                               (snap*(1-.4*diag))[:,None]*c["milk"]+hat[:,None]*c["sky"])
    # The far square carries the five shadows, stretched by the bass.
    r = v["echo"]+v["turn"]+.18*np.sin(3.14*phase)
    echo = np.abs(r-np.rint(r))
    rim = .066+.128*e.rumble+.063*launch
    shadow = (echo<rim)*(echo>.048)*((r%2<1)|(launch>.1))*(drive*(.23+.35*e.rumble+.23*launch))
    rgb[v["back"]] += shadow[:,None]*palette[np.rint(r).astype(int)%5]
    rgb *= s.light
    # Mitts. Negative space between cuffs makes the fingers readable at distance.
    u = v["u"]-v["turn"]
    col = np.zeros((len(u),3),np.float32)
    for sign in (-1,1):
        offset = sign*(.233 + clench*f.knob["Reach"]*(.20 if side else -.166))
        if cross and not side:
            offset -= sign*.16*clench
        if side and sign!=side and (n//16%2 or game==2):
            offset *= .53
        near = np.rint(u-offset)
        who = near.astype(int)%5
        away = abs(u-offset-near)/f.knob["Mitts"]
        solo = v["singers"][who]
        width = .079+.018*drive+.029*solo+.027*launch
        palm = (away<width)*(.46+.26*drive+.28*solo+.18*launch)
        seam = (away>width*.68)&(away<width)
        palm *= (who!=4)|seam
        cuff = (away>width+.028)&(away<width+.048)
        col += palette[who]*palm[:,None]+c["milk"]*((cuff*(.10+.68*solo)+
                    (away<width*.57)*solo*(.65+.35*h.level)))[:,None]
    p = np.rint(2*u)
    star = v["stars"][p.astype(int)%10]
    gap = abs(2*u-p)
    rays = (gap<.08+.10*star) | ((gap<.43*star)&v["finger"])
    col += c["milk"]*(rays*star*(.61+.5*drive))[:,None]
    rgb[v["face"]] += col*s.hero_light
    rgb *= (.24+.76*min(1.,3*f.energy))*(.2+.8*min(1.,max(0.,s.togo/8)))
