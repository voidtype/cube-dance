"""Sweat. Two brick-red bare feet on the hot tiles, a hand on the fridge.
Each sung syllable tugs the handle. The longer he sings the farther the
cold spills across the sill. The chorus throws the door wide, lights the
bulb and three glass shelves and cools the bather pink from the feet up.
On subsequent visits he changes sides and starts pulling out the shelves."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sweat (A La La La La Long)", "artist": "Inner Circle", "bpm": 173.01, "seconds": 225}
SWATCHES = {"brick": "#ff2006", "heat": "#ff7900", "mint": "#00ffbb",
            "glass": "#cefff2", "pink": "#ff5494"}
KNOBS = {"draft": Knob(1., .35, 1.6), "stride": Knob(1., .45, 1.65)}
PADS = {"handle": Pad("fire", "mint"), "freezer": Pad("hold", "glass")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    uprights = cube.posts | (cube.corners & (z>0))
    p = np.flatnonzero(uprights)
    low = np.flatnonzero(~uprights & (y<0))
    top = np.flatnonzero(~uprights & (y>=0))
    # Tile path turns the front corners onto the side rails.
    tile = np.where(abs(x)<abs(z), x, np.sign(x)*(2-z))
    return dict(score=Score(), voice=Hero("voice", 310, 1080), p=p, low=low, top=top,
                x=x, y=y, z=z, tile=tile, grain=cube.rng.random(cube.n).astype(np.float32),
                outer=(np.abs(cube.xyz)>1.25).sum(axis=1)>=2, diag=cube.diagonals,
                clock=0., gap=.13, tug=0., note=0, visit=0, heel=0, stride=0.,
                marks=[], kick=9., snap=9., tray=0, chill=0., start=0)


def paint(rgb, ids, col, amount):
    j = np.flatnonzero(amount>.01)
    rgb[ids[j]] += col*amount[j,None]


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(voice=Hero("voice",310,1080), gap=.13, tug=0., note=0, visit=0,
                 marks=[], kick=9., snap=9., tray=0, chill=0., start=0, stride=0.)
    h = a["voice"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        a.update(visit=s.drops, start=e.beats, tray=0, gap=1., marks=[], chill=0.)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            a["visit"] = max(1,sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                               for i,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.1*s.span))
    n = e.beats-a["start"]
    a["clock"] += b
    t = a["clock"]
    turn = -1 if a["visit"]%2 or a["visit"]%6==0 and a["visit"] else 1
    fridge = f.pad["freezer"].held or (s.drops and (s.since<11 or
              (f.track and f.track.phrase and f.track.phrase.kind=="chorus") or
              (not f.track and s.storm>.65 and s.since<48)))
    rush = min(1., max(0., (11-s.since)/3))
    go = max(s.drive,rush)
    if h.note or f.pad["handle"].pressed:
        a["tug"] = 1.
        a["note"] += 1
        a["tray"] = (a["tray"]+1+(h.pitch>.58))%3
        a["gap"] = min(1.,a["gap"]+(.62 if f.pad["handle"].pressed else .14))
    a["tug"] *= np.exp(-b/.53)
    voice = max(a["tug"],h.level*.8)
    target = 1. if fridge else .045+.28*h.level+.10*(n//8%2)
    a["gap"] += (target-a["gap"])*(1-np.exp(-b/(.33 if target>a["gap"] else 1.22)))
    a["chill"] += (float(bool(fridge))-a["chill"])*(1-np.exp(-b/(2.8 if fridge else 1.7)))
    door = min(1.,a["gap"]*f.knob["draft"])
    cold = a["chill"]
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["snap"] = 0. if e.snap else a["snap"]+b
    k, clap = a["kick"],a["snap"]
    if e.kick or s.drop:
        a["heel"] ^= 1
        a["stride"] += f.knob["stride"]*(.49+.24*e.rumble)
        spot = 1.52*np.sin(a["stride"])*(1-.8*cold)
        a["marks"] = a["marks"][-3:]+[[spot,a["heel"],0.]]
    # The tiles. The feet alternate inside and outside rails and retract
    # to the sill as the door opens. A heelprint retains the heat longer.
    i = a["low"]
    d = a["tile"][i]*turn
    front = (a["z"][i]>.01)
    wave = .11*np.sin(8*d+t*1.5)+.08*np.sin(13*d-2*t)
    tiles = (np.cos(8.8*d)>.49) & front & (abs(d)>.71)
    paint(rgb,i,c["heat"],tiles*(.23+.4*e.rumble)*(.99-.9*cold))
    for foot in a["marks"]:
        foot[2] += b
        loc,heel,age = foot
        diff = d-loc
        toe = abs(diff-.18)<.13
        sole = (abs(diff+.11)<.18+.12*e.thump) | (toe & (age<.73))
        lane = (a["outer"][i]==heel) | (age<.52)
        paint(rgb,i,c["pink"] if cold>.43 else c["brick"],
              front*sole*lane*max(0.,1-age/2.8)*(.65+.51*go))
    # The milk-white spill runs downstage and splits along the floor.
    spill = (2.56*door+.49*e.rumble)-abs(d-.42)-wave
    mist = .47+.44*np.sin(4*d-1.4*t+1.6*a["outer"][i])**2
    paint(rgb,i,c["mint"],front*(spill>0)*(spill<1.05+.65*cold)*mist*(.42+.5*door)*(a["grain"][i]<.64))
    paint(rgb,i,c["glass"],front*(abs(spill)<.12)*(.46+.43*go))

    i = a["p"]
    x,y,z = a["x"][i]*turn,a["y"][i],a["z"][i]
    # Hot air rises behind him in slow, distorted bars.
    shimmer = np.sin(5.7*y-1.5*t+1.8*x+.72*np.sin(9*y+t))
    paint(rgb,i,c["heat"],(z<0)*(shimmer>.64)*(.25+.34*e.rumble)*(1-.98*cold))
    # A hot body with a gap between head and shoulders. The bass
    # rocks his weight across the threshold. Ice climbs from his toes.
    lean = .21*np.sin(t*np.pi/4)+.43*e.rumble-.27
    sill = -1.+cold*1.94+.22*e.thump
    skin = (z>0)&(x<0)&(((y>-.48+lean)&(y<.27+lean)) | (abs(y-.63-lean)<.13))
    if fridge:
        skin &= a["outer"][i] | a["diag"][i]
    paint(rgb,i,c["brick"],skin*(y>sill)*(.41+.46*e.rumble))
    paint(rgb,i,c["pink"],skin*(y<=sill)*(.53+.28*e.thump))
    # The thin vertical crack widens onto adjacent strips.
    blade = (z>0)&(x>0)&((a["outer"][i] & (abs(y)<.42+.59*door)) | (abs(y)<door*.54))
    if fridge:
        blade &= a["outer"][i]
    paint(rgb,i,c["mint"],blade*(.37+.52*door))
    if fridge or cold>.12:
        # The three glass edges project onto both jambs. Each syllable
        # slides a different shelf out, the skank tips it at the back.
        for j in range(3):
            chosen = j==a["tray"]
            tilt = .09*e.crack*x*(-1 if n//8%2 else 1)
            height = -.54+.52*j+tilt
            if a["visit"]%2==0 or s.scene%2:
                height += (.11 if chosen else -.03)*voice
            edge = np.abs(y-height)
            pane = edge<.064+(.075*voice if chosen else .013)+.019*rush
            reflect = (z>0) | (chosen & (x>0))
            paint(rgb,i,c["glass"] if chosen else c["mint"],
                  pane*reflect*(1.04 if chosen else .67)*max(cold,rush,.43))
        fog = (y<-.71+.14*e.rumble+.09*np.sin(t*2+x))&(z>0)&(a["grain"][i]>.58)
        paint(rgb,i,c["glass"],fog*(.32+.41*door)*max(cold,rush))
    # Snare knocks the bulb sideways. Its pool of light swings over
    # the open wedge, leaving the other end of the lintel in the dark.
    j = a["top"]
    u = a["tile"][j]*turn
    near = a["z"][j]>.65
    tilt = .49*np.sin(5.8*clap)*np.exp(-clap/1.65)*(-1 if n//8%2 else 1)
    beam = np.abs(u-tilt)
    wedge = (abs(u-1+door)<door) & ((abs(u)>.49) | a["outer"][j])
    paint(rgb,j,c["mint"],wedge*near*(.29+.38*door))
    paint(rgb,j,c["glass"],near*(beam<.11+.21*door)*(.31+.57*door))
    if clap<1.2:
        paint(rgb,j,c["heat"] if not fridge else c["mint"],
              (abs(beam-1.55*clap)<.21)*(a["z"][j]>-.2)*(1-clap/1.2)*go)
    if k<1.:
        # Compressor kick. A low cold front climbs the four legs.
        shock = (abs(y+.91-1.05*k)<.19)&(z>0)
        paint(rgb,i,c["mint"] if fridge else c["brick"],shock*go*(1-k)*.92)
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))*(1-.16*voice)
    # The hand moves a notch per syllable and hangs there on a long vowel.
    handle = (-.28,.04,.38,.04)[a["note"]%4]+.2*(h.pitch-.5)
    hand = (x>0)&(z>0)&(abs(y-handle)<.115+.075*voice) & ((not fridge) | a["outer"][i])
    paint(rgb,i,c["glass"],hand*s.hero_light*(.43+.84*voice))
    rgb *= min(1.,.13+3*f.energy)
