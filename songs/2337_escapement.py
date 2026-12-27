"""Just a beat. A blue steel anchor rocks above a copper escape wheel.
The kick lets exactly one tooth through. A bass growl flexes its spokes
and the clap knocks the anchor back. The voice picks out a sapphire tooth.
In the break the wheel hangs by one pallet. At the drop it slips free,
runs gold for eight beats and jams on the sapphire. Next it spins in
reverse, then the inner and outer rims break loose in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Just A Beat", "artist": "Jack Beats", "bpm": 128.0, "seconds": 245}
SWATCHES = {"steel": "#158fff", "chrome": "#c0eeff", "jewel": "#0053ff",
            "copper": "#fb5102", "gold": "#ffbb1e"}
KNOBS = {"swing": Knob(1., .3, 1.4), "teeth": Knob(1., .6, 1.4)}
PADS = {"release": Pad("fire","gold"), "tick": Pad("fire","chrome")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Project each point of the rim from a hub below centre. The two
    # tracks have a small angular offset so that each tooth has a rake.
    i = np.flatnonzero((z>.78) & (y<.78))
    angle = np.arctan2(x[i],-y[i]-.32)/TAU
    outer = np.maximum(abs(x[i]),abs(y[i]))>.91
    rail = np.flatnonzero(cube.rails & (abs(z)<.78))
    crown = np.flatnonzero((z>.78) & (y>=.78))
    j = np.flatnonzero((z<-.78) & (y<.74) & ~cube.corners)
    return dict(score=Score(), sound=Hero("lead",295,960), bass=Hero("bass",45,230),
                rim=i, angle=angle, outer=outer, y=y[i], x=x[i], front=z[i]>.9,
                crown=crown, u=x[crown], bevel=y[crown]>.91, rail=rail, d=z[rail],
                top=y[rail]>0, side=np.sign(x[rail]), rear=j,
                echo=np.arctan2(x[j],-y[j]-.32)/TAU, step=0., angle_now=0., arm=0.,
                flip=1, age=99., kick=9., slap=9., ring=9., gem=0., pitch=.5,
                clock=0., start=0, run=0, catch=9., pull=0.)


def add(rgb,i,c,light):
    j = np.flatnonzero(light>.006)
    rgb[i[j]] += light[j,None]*c


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(sound=Hero("lead",295,960),bass=Hero("bass",45,230),step=0.,
                 angle_now=0.,arm=0.,flip=1,age=99.,kick=9.,slap=9.,ring=9.,
                 gem=0.,pitch=.5,clock=0.,start=0,run=0,catch=9.,pull=0.)
    h, bass = w["sound"], w["bass"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    bass.hear(f.audio,e,f.dt,s.span)
    w["clock"] += b
    for key in ("age","kick","slap","ring","catch"):
        w[key] += b
    release = s.drop or f.pad["release"].pressed
    if release:
        w.update(age=0.,start=e.beats,run=w["run"]+1,catch=9.)
        if s.drop and f.track and f.track.phrases:
            ph = f.track.phrases
            w["run"] = max(s.drops,sum(p.kind=="chorus" and (not i or ph[i-1].kind!="chorus")
                                      for i,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    t, age = w["clock"],w["age"]
    n = e.beats-w["start"]
    free = age<8
    way = -1 if w["run"]%3==2 else 1
    drive = max(s.drive, min(1.,max(0.,10-age)))
    act = (s.scene+w["run"])%3
    hit = e.kick or f.pad["tick"].pressed
    if (hit and w["catch"]>.72) or release:
        w["kick"] = 0.
        w["flip"] *= -1
    if e.snap:
        w["slap"] = 0.
    # A release runs up to speed, then hits a mechanical stop.
    if free:
        w["step"] += way*b*(1.8+3.8*min(1.,age/3))
        w["angle_now"] = w["step"]
    elif age-b<8:
        w["step"] = w["angle_now"] = round(w["step"])
        w["catch"],w["flip"] = 0.,way
    else:
        if hit and w["catch"]>.72:
            w["step"] += way
        w["angle_now"] += (w["step"]-w["angle_now"])*(1-np.exp(-b/.073))
    if h.note or (h.on and w["ring"]>.24 and abs(h.pitch-w["pitch"])>.19):
        w.update(ring=0., pitch=h.pitch, gem=(1 if w["gem"]<=0 else -1)*(.065+.235*h.pitch))
    if bass.note:
        w["pull"] = 1.
    w["pull"] *= np.exp(-b/.46)
    torque = min(1., .58*bass.level+.45*e.rumble+.28*w["pull"])
    kick, clap = np.exp(-w["kick"]/.32),np.exp(-w["slap"]/.41)
    stop = np.exp(-w["catch"]/.62)
    note = max(.75*h.level,np.exp(-w["ring"]/.47),stop)
    arm_target = w["flip"]*(1-.78*clap) if not free else 0.
    w["arm"] += (arm_target-w["arm"])*(1-np.exp(-b/.1))
    lean = w["arm"]*f.knob["swing"]
    # The anchor has a fixed pivot and two ends, one of which reaches
    # down a post to catch the wheel while the other folds onto the crown.
    i,u = w["crown"],w["u"]
    lift = min(1.,age*4) if free else 0.
    pivot = abs(u-.13*lean)
    reach = .62-.41*lift+.29*clap
    fork = abs(abs(u-.29*lean)-reach)
    steel = (fork<.16+.13*clap) | ((pivot<reach) & w["bevel"] & (pivot>.13))
    power = .55+.36*drive
    add(rgb,i,c["steel"],steel*power)
    add(rgb,i,c["chrome"],((fork<.067) | (pivot<.10))*(.54+.45*clap+.31*stop))
    # Depth rails carry the blow into the bearing. Hats catch its knurling.
    j,z,top = w["rail"],w["d"],w["top"]
    strike = np.where(top,w["slap"],w["kick"])
    shock = np.clip(1.45-abs(z-.74+2.13*strike)*3.2,0,1)
    along = (w["side"]==w["flip"]) ^ top
    add(rgb,j,c["steel"],shock*(.35+.65*along)*drive)
    hat = max(0.,1-abs(f.audio.beat-.51)*4.6)*min(1.,e.air*3)
    add(rgb,j,c["chrome"],(np.cos(21*z)>0)*hat*top*.75)
    axle = abs(z+.54-1.08*torque)
    add(rgb,j,c["copper"],(~top)*(axle<.15+.25*torque)*drive*(.55+.45*torque))
    if free:
        add(rgb,j,c["gold"],(abs(z-.54*np.sin(age*2.34+w["side"]))<.32)*.82)

    # Only the angular positions of teeth move. Each has a blunt leading
    # edge, a swept flank and a black space before the next.
    i,q = w["rim"],w["angle"]
    turn = w["angle_now"]
    if free and w["run"]%3==0:
        turn = np.where(w["outer"],turn,-turn)
    teeth = 12 if act!=1 else 9
    phase = q*teeth-turn
    delta = phase+.13*w["outer"]+.075*w["front"]+.23*torque*(~w["outer"])
    dist = delta-np.rint(delta)
    width = (.146+.076*torque+.046*kick)*f.knob["teeth"]
    tooth = (dist>-.12) & (dist<width)
    shoulder = (w["y"]>.19+.52*lift-.38*lean*np.sign(w["x"]))
    quiet = (s.calm>4 or s.togo<14) and not free
    if quiet:
        tooth &= (abs(q)<.14) | (w["outer"] & (q*lean<0))
    pawl = shoulder & (abs(w["x"])>.78)
    add(rgb,i,c["steel"],pawl*(.52+.43*clap+.27*stop))
    under = ~pawl
    bevel = np.clip(1-abs(dist+.07)*10,0,1)
    if quiet:
        bevel *= tooth
    # A travelling reflection lets the audience follow a full rotation,
    # even when the teeth overlap into one bright gold arc.
    shine = np.cos((q-turn/teeth)*TAU*(2 if n//8%2 else 1))
    if free:
        blur = np.clip(.63+.64*shine,0,1)
        add(rgb,i,c["gold"],under*blur*(.65+.29*torque))
        add(rgb,i,c["copper"],under*tooth*.53)
    else:
        add(rgb,i,c["copper"],under*tooth*(.42+.43*drive+.19*kick))
        add(rgb,i,c["gold"],under*bevel*(.22+.36*torque+.38*kick)*(.72+.28*shine))
        # One oversize drive tooth shows the advance even when the other
        # notches line up exactly with the last set.
        index = abs(phase-4*np.rint(phase/4))
        spur = under & (index<.38) & (dist<.3)
        if not quiet:
            add(rgb,i,c["gold"],spur*(.45+.47*kick))
    if drive>.3 and not quiet and (s.opened>=8 or s.drops):
        rear = w["echo"]*teeth+w["angle_now"]*(1 if n//16%2 else -1)
        rim = abs(rear-np.rint(rear))<.10+.09*torque
        add(rgb,w["rear"],c["jewel"],rim*drive*(.27+.25*torque))
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))
    # A single blue tooth answers each note. The catch pins it to the pallet.
    if w["catch"]<.95:
        hold = min(1.,(.95-w["catch"])*3)
        rgb[i[under]] *= 1-.98*hold
        rgb[w["rear"]] *= 1-hold
        at = .296*way
        note = max(note,hold)
    else:
        at = w["gem"]
    gap = abs(q-at)
    gem = gap < .033+.043*note
    rgb[i[gem]] *= .08
    add(rgb,i,c["jewel"],gem*(.45+.58*note)*s.hero_light)
    add(rgb,i,c["chrome"],(gap<.013+.018*note)*note*s.hero_light)
    rgb *= min(1.,.13+3*f.energy)
