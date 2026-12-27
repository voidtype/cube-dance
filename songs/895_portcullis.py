"""Orck. A black ram slung between four iron runners. Each low strike drives
its red binding towards us. The metallic riff dents two cold gate bars at
the height of the note, leaving the older dents behind. In the break the
gate hangs by its hinges. The ram tears through on the drop, splitting
each bar into three lengths which fly round the corners. On the return the
whole gate has fallen sideways, then a second gate breaks behind the first.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Orck", "artist": "Gesaffelstein", "bpm": 182.0, "seconds": 189}
SWATCHES = {"iron": "#a5040b", "heat": "#ff180b", "steel": "#ffe0df"}
KNOBS = {"Throw": Knob(1, .35, 1.45), "Fracture": Knob(1, .2, 1.6)}
PADS = {"Breach": Pad("fire", "heat"), "Turn gate": Pad("toggle", "steel")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    side = cube.rails & (abs(z) < abs(x))
    rails = np.flatnonzero(side)
    rims = []
    for face in (z > 0, z < 0):
        i = np.flatnonzero(face & ~side)
        axes = []
        for a,b in ((x[i],y[i]), (y[i],x[i])):
            # Signed distance from each bar's waist, continuing round the lintel
            u = np.where(abs(a)>abs(b), b, np.sign(b)*(2-abs(a)))
            axes.append((u, np.sign(a), abs(a)>.92))
        rims.append((i,axes,cube.diagonals[i]))
    return dict(score=Score(), hero=Hero("lead",275,455), rails=rails, depth=z[rails],
                pair=np.sign(x[rails]*y[rails]), rims=rims,
                dents=[], note=9., pitch=.5, count=0, kick=9., clap=9., push=0.,
                bass=0., start=0, breach=99., clock=0., blows=0, turn=0)


def band(d,w):
    return np.clip((w-np.abs(d))*35+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(dents=[],note=9.,count=0,kick=9.,clap=9.,push=0.,bass=0.,
                 start=0,breach=99.,clock=0.,blows=0,turn=0,hero=Hero("lead",275,455))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    if s.drop:
        v.update(start=e.beats,blows=0,dents=[])
        v["turn"] = s.drops-1
        if f.track and f.track.phrase:
            v["turn"] = max(0,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))-1)
    n = e.beats-v["start"]
    v["breach"] = 0. if s.drop or f.pad["Breach"].pressed else v["breach"]+b
    age = v["breach"]
    burst = min(1.,max(0.,(10-age)/2))
    drive = max(s.drive,burst)
    axis = (v["turn"] + n//32 + f.pad["Turn gate"].active)%2
    stagger = n//8%2
    split = n//16%2
    if e.kick:
        v["blows"] = min(8,v["blows"]+1)
    if s.calm > 5:
        v["blows"] = 0
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.13))
    bass,k,q = v["bass"],v["kick"],v["clap"]
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.24):
        v.update(pitch=h.pitch,note=0.,count=v["count"]+1)
        v["dents"] = v["dents"][-3:]+[[0.,(round(h.pitch*6)-3)*.205,(-1)**v["count"]]]
    for dent in v["dents"]:
        dent[0] += b
    # Each kick brings the blunt end up to the gate, then gravity takes it back.
    impact = max(0.,1-k/1.35)**2
    v["push"] += (impact-v["push"])*(1-np.exp(-b/.085))
    i,z = v["rails"],v["depth"]
    nose = .84-1.48*(1-v["push"]*f.knob["Throw"])*min(1.,age/1.6)
    d = nose-z + .13*v["pair"]*stagger
    binding = band(d,.105+.13*bass+.095*burst)
    rear = band(d-.55,.052+.048*drive)
    rgb[i] += c["heat"]*(binding*(.3+.66*drive))[:,None]
    rgb[i] += c["iron"]*(rear*(.35+.62*drive))[:,None]
    # Hat on the return stroke picks out the rivets.
    hat = max(0.,1-abs(f.audio.beat-.52)*5)*min(1.,e.air*3)
    rgb[i] += c["steel"]*((abs(d)<.39)*(np.cos(32*d)> .2)*hat*.66)[:,None]

    build = min(1.,max(0.,s.togo/8))
    torn = max(burst,s.storm*.86 if s.drops else 0.)
    for back,(i,axes,diagonal) in enumerate(v["rims"]):
        u,side,outer = axes[axis ^ (back and split)]
        power = (.17+.39*drive+.24*burst) if back else 1.
        if back and (s.calm>4 or not (burst or split and s.drops)):
            continue
        # The dark gap opens from the note. A pair of cut ends runs up
        # and down each post and folds onto the horizontal at the corner.
        delay = back*(.55 if v["turn"]>=2 else 1.1)
        flight = max(0.,age-delay)
        shear = side*(.34*stagger+.32*np.sin(v["clock"]*.75)*split)
        bow = (.045*v["blows"]+.30*v["push"])*f.knob["Throw"]
        opening = (.14+bow+.15*bass)*drive
        if flight < 4:
            opening = .24+1.08*np.sin(np.pi*flight/4)**.7
        if v["turn"]>=2 and burst:
            # One end tears free first. The other is held fast by its pin.
            shear += side*.72*np.cos(flight*1.6)*burst
        r = abs(u-shear)
        start = opening + .13*(~outer)*drive
        gap = r-start
        span = .68+.19*bass+.26*burst
        if s.calm>4:
            gap = r-(.51+.23*np.sin(.44*v["clock"]+side))
            span = .4
        # Three unequal shards, the smaller pieces outrun the long one.
        fracture = f.knob["Fracture"]*torn
        shard = ((gap>=0)&(gap<.32)) | (abs(gap-.51-.11*fracture)<.096)
        shard |= (gap>.74+.23*fracture)&(gap<span+.34*fracture)
        skin = shard*(outer | (gap<.24) | (torn>.4))
        red = skin*(.48+.42*drive+.15*burst)
        steel = band(gap-.065,.058+.055*burst)*(.45+.32*drive)
        # Snare knocks the broken hinge pins in from both ends of the lintel.
        pin = band(r-(1.92-1.65*min(q,1.)),.17+.12*split)*max(0.,1-q)*drive
        hinge = diagonal*(.24+.55*bass)*drive*((u*side>0) == bool(stagger))
        if back:
            power = power*(u*side*(1-2*(n//2%2))>0)
        colour = np.maximum(hinge,red)*power
        cold = np.maximum(steel,pin*.8)*power
        if burst:
            rim = band(r-1.68+.23*np.sin(2*flight),.20)*burst
            if v["turn"]>=2:
                rim *= (u*side<0)
            colour = np.maximum(colour,rim*power)
        if not back:
            for j,(t,at,hand) in enumerate(reversed(v["dents"])):
                if t>2.5:
                    continue
                if split:
                    at = at*side
                scar = abs(u-at)-min(.62,t*.67)*torn
                if j==0:
                    force = max(np.exp(-t/.55),.84*h.level)
                    bright = band(scar,.15)*force*(.55+.45*(side==hand))
                    colour *= 1-.95*bright
                    cold = np.maximum(cold,bright)
                else:
                    colour += ((abs(scar)<.075)&(side==hand))*(.54*np.exp(-t/1.25))
        rgb[i] = c["heat"]*colour[:,None] + c["steel"]*cold[:,None]
    rgb *= min(1.,.17+3*f.energy)*s.light*(.22+.78*build)
