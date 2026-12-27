"""A-Trak gets his fingers on the escape wheel. Kick advances the ratchet,
clap rocks the fork and scratches the rim backwards. A sung note takes a mint
jewel straight to a new tooth. In the break the fork traps a sliver of vinyl.
Drop the needle and the wheel backspins, brakes, then kicks forward in chunks.
On later releases the two grooves scratch in canon, skip and lock together.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Just a Beat - A-Trak Remix", "artist": "Jack Beats", "bpm": 128.0, "seconds": 268}
SWATCHES = {"rim":"#bfff00", "fork":"#8311ff", "stone":"#00ffb2", "glint":"#e6fff9"}
KNOBS = {"scratch":Knob(1,.2,2.2), "rake":Knob(1,0,2)}
PADS = {"rewind":Pad("fire","stone"), "brake":Pad("hold","fork")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    rim = np.flatnonzero((z>.77)&(y<.7))
    arm = np.flatnonzero((z>.77)&(y>=.7))
    side = np.flatnonzero((abs(z)<.76)&cube.rails)
    rear = np.flatnonzero(cube.posts&(z<0))
    return dict(score=Score(),vocal=Hero("lead",325,945),bass=Hero("bass",49,242),
                rim=rim, q=np.arctan2(x[rim],-y[rim]-.18)/TAU,
                lip=(np.maximum(abs(x[rim]),abs(y[rim]))>.92), face=z[rim]>.92,
                arm=arm, a=x[arm], ridge=y[arm]>.91, diagonal=cube.diagonals[arm], side=side, z=z[side],
                high=y[side]>0, bank=np.sign(x[side]), rear=rear, height=y[rear],
                hand=np.sign(x[rear]), clock=0.,turn=0.,goal=0.,shift=0.,clap=9.,kick=9.,
                run=0, start=0, age=99., catch=9., rock=1., lean=0., note=9., pitch=.4,
                stone=.12, old=-.12, pull=0., cut=0., pressure=0.)


def paint(rgb,i,col,a):
    j = np.flatnonzero(a>.012)
    rgb[i[j]] += col*a[j,None]


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(vocal=Hero("lead",325,945),bass=Hero("bass",49,242),turn=0.,goal=0.,
                 shift=0.,clap=9.,kick=9.,run=0,start=0,age=99.,catch=9.,note=9.,
                 stone=.12,old=-.12,pull=0.,cut=0.,pressure=0.)
    h,bass = w["vocal"],w["bass"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    bass.hear(f.audio,e,f.dt,s.span)
    for key in ("clock","clap","kick","age","catch","note"):
        w[key] += b
    if s.drop or f.pad["rewind"].pressed:
        w.update(age=0.,start=e.beats,run=w["run"]+1,catch=9.,cut=0.)
        if s.drop and f.track and f.track.phrases:
            ph = f.track.phrases
            w["run"] = max(s.drops,sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                                for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.18*s.span))
    n,age,t = e.beats-w["start"],w["age"],w["clock"]
    swap, split, act = n//8%2,n//16%2,(w["run"]+s.scene)%3
    released = age<8
    go = max(s.drive, min(1.,max(0.,10-age)))
    quiet = s.calm>4 and not released
    if e.kick or s.drop:
        w["rock"] *= -1
        w["kick"] = 0.
    if e.snap:
        w.update(clap=0.,cut=1.)
    if bass.note:
        w["pull"] = 1.
    w["pull"] *= np.exp(-b/.36)
    torque = min(1.,.54*e.rumble+.48*bass.level+.31*w["pull"])
    w["pressure"] += (torque-w["pressure"])*(1-np.exp(-b/.105))
    weight = w["pressure"]
    if h.note or (h.on and w["note"]>.23 and abs(h.pitch-w["pitch"])>.15):
        w.update(old=w["stone"],stone=-np.sign(w["stone"])*(.054+.213*h.pitch),
                 pitch=h.pitch,note=0.)
    k,d = w["kick"],w["clap"]
    punch,slap = np.exp(-k/.33),np.exp(-d/.38)
    # Release the anchor for two bars. A hard reverse spin gives way to
    # alternate forward and reverse cuts and finally the stationary catch.
    direction = 1 if not swap else -1
    if not f.pad["brake"].held:
        if released:
            speed = -5.8*max(0.,1-age/4)**2 if age<2 else (1 if int(age)%2 else -1)*(2.3+weight)
            if act==1:
                speed *= -1
            if act==0 and age>2:
                speed *= 1.48 if age%1<.52 else -.28
            w["goal"] += b*speed
        elif age-b<8:
            w.update(goal=round(w["turn"]),catch=0.,cut=0.)
        elif e.kick and w["catch"]>.52:
            w["goal"] += direction*(2 if act==2 and n%4==3 else 1)
        w["turn"] += (w["goal"]-w["turn"])*(1-np.exp(-b/.083))
        # The hand pulls the record back and lets it spring to the same groove.
        w["cut"] *= np.exp(-b/.36)
        drag = w["cut"]*min(1.,7*d)*f.knob["scratch"]*go
        w["shift"] = (1.68 if split else 1.09)*drag
    stop = max(np.exp(-w["catch"]/.54),float(f.pad["brake"].held))
    voice = max(np.exp(-w["note"]/.44),.79*h.level,stop)
    # Two prongs with a common pivot. The clap folds one under the other.
    w["lean"] += (w["rock"]*(1-1.66*slap)-w["lean"])*(1-np.exp(-b/.118))
    tilt = w["lean"]*(.22 if released else .38)
    i,u = w["arm"],w["a"]
    pivot = abs(u-.25*tilt)
    fork = abs(abs(u-tilt)-(.53-.31*released+.19*slap+.17*stop))
    shaft = (pivot<.46)&w["ridge"]&(pivot>.14)
    paint(rgb,i,c["fork"],(shaft|(fork<.122+.09*slap))*(.62+.35*go))
    paint(rgb,i,c["glint"],((fork<.046)|(pivot<.084))*(.47+.28*slap))
    paint(rgb,i,c["stone"],w["diagonal"]*max(stop,.68*slap,.75*released))
    # The impact travels down the axle. Hat taps notch the two upper bearings.
    i,z,top = w["side"],w["z"],w["high"]
    stamp = abs(z-.75+np.where(top,d,k)*2.36)
    live = (w["bank"]==w["rock"])^top
    paint(rgb,i,c["fork"],(stamp<.258)*live*go)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = min(1.,4*e.air)*max(0.,1-abs(phase-.5)*5)
    paint(rgb,i,c["glint"],(np.sin(22*z+3*swap)>.27)*top*hat*.83)
    hub = abs(z+.52-1.16*weight)
    paint(rgb,i,c["rim"],(hub<.13+.13*weight)*(~top)*go*(.45+.52*weight))
    if released:
        paint(rgb,i,c["stone"],(abs(z-.44*np.cos(age*2.8+w["bank"]))<.28)*.87)
    # Bass flexes the rake of the teeth. Every fourth one is cut deeper,
    # so the kick reads even after the wheel has moved by a whole tooth.
    i,q,lip = w["rim"],w["q"],w["lip"]
    teeth = (12,16,10)[act]
    rot = w["turn"]-direction*w["shift"]
    if (released and act==0) or split:
        rot = np.where(lip,rot,-w["turn"]-.42*w["shift"])
    angle = q*teeth-rot
    skew = f.knob["rake"]*(.145*lip+.086*w["face"]+.31*weight*(~lip))
    a = angle-skew
    edge = a-np.rint(a)
    index = abs(a-4*np.rint(a/4))
    thick = .108+.064*weight+.032*punch+.078*(index<.48)
    tooth = (edge>-.126)&(edge<thick)
    pawl = (abs(q)>.307-.138*tilt*np.sign(q)) & (not released)
    if quiet:
        tooth &= (abs(q)<.11) | ((q*w["rock"]<0)&lip)
        pawl &= q*w["rock"]>0
    paint(rgb,i,c["fork"],pawl*(.58+.24*slap+.18*stop))
    beam = np.cos(TAU*angle/teeth*(2 if split else 1))
    show = (~pawl)*(1-.9*stop)
    paint(rgb,i,c["rim"],tooth*show*(.44+.30*go+.17*punch)*(.83+.17*beam))
    paint(rgb,i,c["glint"],tooth*(edge<-.058)*show*(.26+.47*punch))
    if released:
        paint(rgb,i,c["stone"],(beam>.16)*(~tooth)*(.55+.22*weight))
    elif not quiet:
        paint(rgb,i,c["fork"],(index<.39)*lip*(~tooth)*show*(.47+.53*weight))
    # The other end of the axle jumps up on each bass attack.
    y = w["height"]
    twist = w["hand"] if split else 1
    ring = abs(y*twist+.58-1.21*weight)
    paint(rgb,w["rear"],c["fork"],(ring<.185+.12*go)*((w["hand"]>0)==bool(swap))*go*(.38+.35*weight))
    rgb *= s.light*(.18+.82*min(1.,s.togo/8))
    # Scratching leaves the last syllable in the inner groove. At the
    # catch the jewel skips to the tooth under the anchor and stays put.
    gem = w["stone"] if stop<.25 else .265*w["rock"]
    dist = abs(q-gem)
    bright = dist<.021+.029*voice
    rgb[i[bright]] *= .09
    paint(rgb,i,c["stone"],bright*(.57+.52*voice)*s.hero_light)
    paint(rgb,i,c["glint"],(dist<.013+.014*voice)*voice*s.hero_light)
    paint(rgb,i,c["stone"],(abs(q-w["old"])<.033)*(~lip)*slap*go*s.hero_light)
    rgb *= min(1.,.16+3*f.energy)
