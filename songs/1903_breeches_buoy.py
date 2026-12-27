"""Rocket Guns Blazin'. A wreck on the far sill, breaking seas below.
Each high call sends a crimson rocket up a front post and over the roof,
paying out a white line that falls slack. The drop hooks the wreck. The
hawser cracks tight and orange life belts bounce down it on every kick.
The second rescue comes from the other beach, then two crews work together."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rocket Guns Blazin'", "artist": "The Prototypes", "bpm": 174.0, "seconds": 296}
SWATCHES = {"sea":"#036a96", "spray":"#78edff", "line":"#efffff",
            "rocket":"#ff003a", "belt":"#ff6500"}
KNOBS = {"range":Knob(1.,.55,1.35), "swell":Knob(1.,.55,1.5)}
PADS = {"fire":Pad("fire","rocket"), "tow":Pad("hold","belt")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    axis = np.abs(cube.xyz).argmin(1)
    # Two mirrored routes from the beach up the posts, over the front
    # and down the other post, then out to sea along a lower side beam.
    arch = ((axis==1)|((axis==0)&(y>0))|cube.corners)&(z>.74)
    floor = (axis==2)&(y<0)&~arch
    track = np.flatnonzero(arch|floor)
    runs = []
    for side in (1,-1):
        a = np.where(axis==1, np.where(side*x<0,1+y,5-y),3+side*x)
        a = np.where(floor,np.where(side*x>0,7-z,12.),a)
        runs.append(a[track].astype(np.float32))
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.random()
    cord = (np.sort(abs(cube.xyz),axis=1)[:,1]>1.258)|cube.diagonals
    # Continuous horizontal distance along the lower edges, away from shore.
    surf = np.where(axis==2, np.sign(x)*(2-z),np.where(z<0,4*np.sign(x)-x,x))
    return dict(hero=Hero("lead",390,1340),score=Score(),runs=runs,track=track,
                cord=cord[track], lane=lane, spray=cube.rng.random(cube.n).astype(np.float32),
                surf=surf, x=x,y=y,z=z,depth=axis==2, sea=0., low=0.,
                kick=9.,snap=9.,start=0,shots=[],crew=[],act=0,turn=0,
                wave=1,age=9.,pitch=.5,point=0)


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(kick=9.,snap=9.,start=0,shots=[],crew=[],act=0,turn=0,
                 low=0.,age=9.,pitch=.5,point=0,hero=Hero("lead",390,1340))
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        w.update(act=s.drops,start=e.beats,shots=[],crew=[])
        if f.track and f.track.phrase:
            w["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    n = e.beats-w["start"]
    act = w["act"]
    blast = max(0.,min(1.,(10-s.since)/2))
    go = max(blast,s.drive)
    tow = bool(act and (s.storm>.5 or go>.65) or f.pad["tow"].held)
    side = (act+1+n//16)%2 if tow else n//8%2
    w["age"] += dt
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+dt
    w["snap"] = 0. if e.snap else w["snap"]+dt
    if e.snap:
        w["wave"] *= -1
    w["low"] += (e.rumble-w["low"])*(1-np.exp(-dt/.16))
    bass = w["low"]
    w["sea"] += dt*(.58+1.19*bass)
    wind,kick,snap = w["sea"], w["kick"], w["snap"]
    note = h.note or h.on and w["age"]>.3 and abs(h.pitch-w["pitch"])>.18
    if note or f.pad["fire"].pressed or s.drop or (e.kick and w["age"]>2.25):
        w.update(age=0.,pitch=h.pitch,turn=1-w["turn"])
        launch = side if tow or n//8%2 else w["turn"]
        reach = min(5.92,(3.18+2.66*h.pitch)*f.knob["range"])
        w["shots"] = w["shots"][-1:]+[[0.,launch,reach]]
    if tow and (e.kick or s.drop):
        w["point"] += 1
        way = w["point"]%2 if act>=3 and n//8%2==0 else side
        w["crew"] = w["crew"][-4:]+[[0.,way]]
    # The bass rolls the breakers sideways. The sharp rim comes off in
    # sheets on a snare, one end of the beach taking the spray at a time.
    x,y,z,p = w["x"],w["y"],w["z"],w["surf"]
    lane = w["lane"]
    swell = np.sin(3.17*p-wind)+.48*np.sin(5.8*p+wind*.73+lane)
    level = -.92+(.13+.23*bass+.13*blast)*swell*f.knob["swell"]
    gap = level-y
    shore = np.where(z>.64,1.,.37).astype(np.float32)
    shoal = (.47+.46*go)*shore
    wet = (gap>.055)*shoal*((z>.66)|(lane>.57))
    foam = (abs(gap)<.037)*(w["spray"]<.55+.31*e.air)*shoal
    splash = y+1-(1.47+.29*x*w["wave"])*min(1.,snap*1.84)
    mist = (abs(splash)<.20)&(w["spray"]>.37)&(x*w["wave"]>0)
    foam += mist*shore*max(0.,1-snap)*(.46+.52*go)
    # A listing hull and two red distress lamps amid the broken water.
    keel = (z<-.8)&(y<-.84)&(np.abs(x-.27*np.sin(wind*.73))<.61)
    hull = keel*(lane>.64)*(.26+.22*bass)
    # The hull sits behind the booth. Hoist its signal up one mast,
    # high enough to be seen through the open front of the frame.
    mast = (z<-.8)&(x*w["wave"]<-.79)
    signal = mast&(abs(y-.28-.32*np.sin(wind))<.14)
    red = signal*(.53+.30*e.thump)
    # The front beach erupts outwards on the kick.
    burst = abs(abs(x)-min(1.,kick*1.79))
    flare = (z>.76)&(y<-.77)&(burst<.31)
    red += flare*max(0.,1-kick)*(.47+.53*go)
    light = s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    for k in range(3):
        rgb[:,k] += light*(wet*c["sea"][k]+foam*c["spray"][k]+hull*c["belt"][k]+red*c["rocket"][k])

    i = w["track"]
    q = w["runs"][side]
    strand = w["cord"]
    line, flame, life = (np.zeros_like(q) for _ in range(3))
    if tow:
        # The taut strand springs across the arch. A recoil travels back
        # from the grapnel, shaking the second strand loose on each snare.
        line += (q<8.1)*strand*(.30+.24*blast+.095*bass)
        crack = abs(q-(8-3.85*s.since))
        line += (crack<.55)*.42
        if s.since<1.7:
            flame += (q<8.1)*(q>8-5*s.since)*(.91-.39*s.since)
        line += (abs(q-6+3.62*snap)<.43)*.36
        if act>=3:
            line += (w["runs"][1-side]>6)*(w["runs"][1-side]<8.1)*strand*.48
    # Orange life belts have a black centre and a pale leading edge.
    clear = np.zeros_like(strand)
    for one in w["crew"]:
        one[0] += dt
        age, way = one
        rope = w["runs"][way]
        pos = 7.33-2.07*age+.23*np.sin(7.7*age)
        away = rope-pos
        ring = (abs(away)<.43+.12*bass)
        clear |= ring
        line[ring] = 0.
        life += ring*(abs(away)>.115)*1.12
        line += (abs(away+.37)<.066)*.47
    w["crew"] = [one for one in w["crew"] if one[0]<3.85]
    # Each new call accelerates out of the muzzle. Misses fall back.
    for j,one in enumerate(w["shots"]):
        one[0] += dt
        age,way,reach = one
        rope = w["runs"][way]
        peak = min(1.,age/1.39)
        head = reach*(1-(1-peak)**2)-max(0.,age-1.39)**2*3.42
        lag = head-rope
        strength = (1. if j==len(w["shots"])-1 else .33)*min(1.,max(0.,(2.55-age)*1.86))
        plume = np.clip(1-lag/(.77+.21*h.level),0,1)*(lag>-.16)
        flame = np.maximum(flame,plume*strength)
        line += (abs(lag)<.115)*strength*.58
        if not tow and j==len(w["shots"])-1:
            line = np.maximum(line,(lag>.28)*(lag<2.35)*strand*.38*strength)
    w["shots"] = [one for one in w["shots"] if one[0]<2.55]
    # Dark gaps in the belts stay visible even when a rocket crosses.
    flame[clear] = 0.
    line[clear] *= .22
    rgb[i[clear]] *= .09
    if not tow:
        # A burning fuse waits at the waterline between high calls.
        flame += (q<.57+.4*h.shine)*(.51+.32*e.thump)
    for k in range(3):
        rgb[i,k] += (light*(life*c["belt"][k]+line*c["line"][k])
                     +s.hero_light*flame*c["rocket"][k])
    rgb *= min(1.,.2+3*f.energy)
