"""The Advent. A pianola plays to an empty stool. The two margins of a
perforated ivory roll creep up through the brass reader, with a plum hammer
for each note on the front rail. The kick works the pedals, bass folds the
bellows and a clap cuts across the sheet. In the break the loose end droops.
On the drop it rips free in great coils. The keyboard carries on unaided,
then a second roll winds the other way and its hammers answer from below."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Advent - Nic Fanciulli Remix", "artist": "Marc Romboy, Nic Fanciulli",
        "bpm": 125.0, "seconds": 414}
SWATCHES = {"paper": "#ffdda5", "brass": "#e59121", "felt": "#aa14f5",
            "key": "#ff9dfa", "fold": "#7010a8"}
KNOBS = {"feed": Knob(1., .2, 2.), "sustain": Knob(1., .3, 2.5)}
PADS = {"tear": Pad("fire", "paper"), "coupler": Pad("hold", "felt")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.rails)
    a = np.flatnonzero(cube.corners)
    along = np.where(abs(z[j])>.76,x[j],z[j])
    # The narrower edges of the paper run on the two outside rods.
    lane = (x[i]>0)*4+(abs(x[i])>.90)*2+(abs(z[i])>.9).astype(int)
    arm = (np.arctan2(z[i],x[i])/np.pi).astype(np.float32)
    return dict(hero=Hero("lead",270,720), score=Score(),
                post=i, y=y[i], front=z[i]>0, lane=lane, arm=arm,
                out=abs(z[i])>.9, side=x[i]>0, rail=j, along=along,
                top=y[j]>0, keys=z[j]>.76, inner=abs(y[j])<.9, depth=abs(z[j])<=.76,
                box=a, near=z[a]>0, high=y[a]>0, east=x[a]>0, diag=cube.diagonals[a],
                teeth=np.clip(((along+.75)*6).astype(int),0,8),
                hammer=np.zeros(9,np.float32), echo=np.zeros(9,np.float32),
                holes=np.zeros((16,8),np.float32), slot=-1, t=0., turn=0., feed=0.,
                snap=9., kick=9., tear=40., note=9., index=4, pitch=.5, start=0, drop=0)


def lay(rgb, i, amount, colour):
    j = np.flatnonzero(amount>.01)
    rgb[i[j]] += amount[j,None]*colour


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",270,720), slot=-1, t=0., turn=0., feed=0.,
                 snap=9., kick=9., tear=40., note=9., index=4, start=0, drop=0)
        for key in ("hammer","echo","holes"):
            v[key].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    v["note"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if s.drop or f.pad["tear"].pressed:
        v.update(tear=0., start=e.beats, drop=v["drop"]+1, turn=0.)
        if s.drop and f.track and f.track.phrase:
            v["drop"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1))
    else:
        v["tear"] += dt
    n, age = e.beats-v["start"],v["tear"]
    act = (s.scene+v["drop"])%3
    bloom = min(1.,max(0.,(10-age)/2))
    go = max(s.drive, .56*e.drive, bloom)
    k, clap, t = v["kick"],v["snap"],v["t"]
    v["feed"] += dt*(.34+go*(.72+1.48*e.thump))*f.knob["feed"]
    v["turn"] += dt*(.33+.56*go+.56*e.rumble)*f.knob["feed"]
    slot = int(v["feed"])
    if slot!=v["slot"]:
        v["slot"] = slot
        v["holes"][slot%16].fill(0.)
    v["hammer"] *= np.exp(-dt/(.60*f.knob["sustain"]))
    v["echo"] *= np.exp(-dt/(1.17*f.knob["sustain"]))
    # Cut a hole for each onset. A held note holds the damper off its string.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.155 and v["note"]>.21):
        key = int(round(8*h.pitch))
        v["echo"][8-v["index"]] = .85
        v.update(note=0., pitch=h.pitch, index=key)
        v["hammer"][key] = 1.
        v["holes"][slot%16,key%8] = 1.
        v["holes"][slot%16,(key+3)%8] = 1.
    if h.on:
        v["hammer"][v["index"]] = max(.74*h.level,v["hammer"][v["index"]])
    if s.drop:
        v["hammer"][(v["drop"]%3)::3] = 1.
    # Paper feeds through a stationary reader. Alternate margins have
    # different hole lengths. The last sixteen rows remember what was played.
    i,y = v["post"],v["y"]
    front, right = v["front"],v["side"]
    lane = v["lane"]
    sag = .17*np.sin(.43*t+v["arm"]*3)*(1-go)
    row = v["feed"]-4.8*(y+.78+sag)+right*(.5+.62*(n//8%2))
    base = np.floor(row)
    cut = v["holes"][base.astype(int)%16,lane]
    phase = row-base
    paper = (phase>.29+.42*cut) & (phase<.78+.13*v["out"])
    height = .26+.4*go+.085*np.sin(t*.63)+.11*e.crack
    winding = (age<12 or (s.storm>.67 and v["drop"] and n%32<16))
    if winding:
        # Rip through the reader, uncurl into a spiral, then pleat it in two.
        turn = v["turn"]
        q = -y if v["drop"]%2==0 else y
        if act==2 or n//8%2:
            q = np.where(right,-q,q)
        if act==0:
            q = 1.7*abs(q)-.66
        wrap = q*(1.24+.42*(n//16%2))+.53*v["arm"]-turn
        crease = abs(wrap-np.rint(wrap))
        torn = (crease<.135+.086*bloom) & ((phase>.19) | v["out"])
        weight = np.where(front,.80,.38*v["out"])*(.67+.33*go)
        lay(rgb,i,torn*weight,c["paper"])
        lay(rgb,i,(abs(crease-.29)<.055)*weight,c["felt"])
        if bloom:
            lay(rgb,i,(crease<.06)*bloom*.52,c["key"])
    else:
        offered = (y<height) & (y>-.75) & (front | (v["out"] & (go>.46) & (right==bool(n//8%2))))
        lay(rgb,i,offered*paper*np.where(front,.51,.21),c["paper"])
        lay(rgb,i,((abs(y-height)<.083) & front)*(.59+.34*e.crack),c["brass"])
        lay(rgb,i,(abs(y-height-.15)<.041)*front*(.53+.36*h.level),c["felt"])
    # The snare scissors through both sheets, reversing every eight beats.
    if clap<.84:
        cut = (y if n//8%2 else -y)+.72-1.96*clap+.16*right
        lay(rgb,i,(abs(cut)<.139)*go*(front | v["out"])*(1-.5*clap),c["felt"])
    # The two pedals open from centre on a kick. The folds between them
    # expand independently with the bass and concertina around the sides.
    j,x = v["rail"],v["along"]
    floor = ~v["top"]
    pedal = abs(abs(x)-.09-1.12*k)<.184
    pleat = (3.7-.84*e.rumble)*x+.27*e.thump
    bellows = (abs(pleat-np.rint(pleat))<.116+.083*e.rumble)
    edge = v["keys"] | v["depth"]
    lay(rgb,j,floor*bellows*edge*(.3+.7*go),c["fold"])
    lay(rgb,j,floor*pedal*edge*go,c["brass"])
    if winding:
        spiral = x*1.42+v["turn"]*(1-2*v["inner"].astype(np.float32))
        curl = abs(spiral-np.rint(spiral))<.125+.08*bloom
        lay(rgb,j,v["depth"]*curl*v["top"]*(.52+.26*bloom),c["paper"])
    # Ratchet teeth in opposite corners move a notch with the kick.
    a = v["box"]
    catch = v["east"] ^ v["high"] ^ bool(n%2)
    tooth = (v["diag"]==catch) & v["near"]
    lay(rgb,a,tooth*(.17+.61*e.thump)*go*(v["diag"] | (e.thump>.22) | (bloom>0)),c["brass"])
    if bloom:
        lay(rgb,a,(~tooth)*v["near"]*bloom*.77,c["felt"])
    hold = min(1., max(0.,s.togo/8))
    rgb *= s.light*(.22+.78*hold)*(1-.2*h.shine)
    # Nine distinct hammers. Alternating felt heads and ivory heels give
    # repeated low notes a visible stroke even when the pitch doesn't change.
    teeth = v["teeth"]
    gap = abs(x-((teeth-4)/6.))
    answer = f.pad["coupler"].held or (winding and (v["drop"]%2==0 or n//8%2))
    hammer = v["hammer"][teeth]
    value = np.where(floor, v["echo"][teeth]*answer, hammer)
    bed = v["keys"] & (gap<.071)
    tone = (.19+.12*go+.1*bloom)*v["top"]*(~v["inner"])*(teeth%2==0)
    lay(rgb,j,bed*(tone+value*1.38)*s.hero_light,c["felt"])
    lay(rgb,j,bed*(.44+.72*(v["inner"]==(value>.54)))*value*s.hero_light,c["key"])
    # A sharp stroke in a silent neighbouring key helps the hammer stand out.
    bounce = abs(teeth-v["index"])==1
    lay(rgb,j,bed*bounce*v["top"]*v["inner"]*np.exp(-v["note"]/.23)*s.hero_light,c["felt"])
    rgb *= min(1.,.24+3*f.energy)
