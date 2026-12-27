"""Timewarp, folded back on itself. A white courier jumps along the scarlet date
line with the synth. The bass concertinas the map, each kick turning the hour
marks inside out and the snare tearing a sunrise across its creases. In the
break the last notes hang like pins on the map. At the drop midnight splits
into two dates, today sending its courier up as yesterday falls. Next time
the old day rushes backwards through the crossing at twice the speed."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Timewarp - Dimension Remix", "artist": "Sub Focus/Dimension", "bpm": 174.0, "seconds": 226}
SWATCHES = {"date": "#ff1634", "noon": "#edfff6", "west": "#8838ff",
            "east": "#ffad19"}
KNOBS = {"pleat": Knob(1., .25, 1.6), "hours": Knob(0., -3., 3.)}
PADS = {"cross": Pad("fire", "noon"), "rewind": Pad("toggle", "west")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    i = np.flatnonzero(cube.rails & (z>-.97))
    horiz = np.abs(x[i]) < np.abs(z[i])
    # Six stamps to a beam, counting east from the middle of the front.
    q = np.where(horiz,np.where(z[i]>0,x[i],4-x[i]),np.where(x[i]>0,2-z[i],6+z[i]))
    j = np.flatnonzero(cube.posts & ((z>0) | (np.abs(x)>1.15)))
    a = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(), hero=Hero("lead",305,540), rails=i, hour=3*q,
                roof=y[i]>0, face=horiz & (z[i]>0),
                post=j, y=y[j], front=z[j]>0, right=x[j]>0, lane=np.abs(x[j])>1.15,
                end=a, lace=cube.diagonals[a], sun=y[a]>0, east=x[a]>0,
                notes=[], clock=0., start=0, kick=9., snap=9., cross=99., hand=1,
                step=0., count=0, bass=0., bend=.4, last=.4, day=0)


def band(x,w):
    return np.clip(.5+30*(w-np.abs(x)),0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",305,540), notes=[], clock=0., start=0, kick=9.,
                 snap=9., cross=99., count=0, step=0., bass=0., day=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    if s.drop:
        v.update(start=e.beats, day=s.drops, count=0)
        if f.track and f.track.phrase:
            v["day"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                           for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    reverse = (v["day"]%2==0 and v["day"]>0) ^ f.pad["rewind"].active
    swap,flip,act = n//8%2,n//16%2,s.scene%3
    v["cross"] = 0. if s.drop or f.pad["cross"].pressed else v["cross"]+b
    age = v["cross"]
    split = max(0.,min(1.,(10-age)/2))
    go = max(s.drive,split)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+b
    k,sn = v["kick"],v["snap"]
    if e.beat:
        v["count"] += (1-2*flip)*(.5 if act==1 else 1.)
    v["step"] += (v["count"]-v["step"])*(1-np.exp(-b/.18))
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.12))
    v["bend"] += (h.pitch-v["bend"])*(1-np.exp(-b/.13))
    low = v["bass"]
    t = v["clock"]
    notes = v["notes"]
    if h.note or (h.on and abs(h.pitch-v["last"])>.16 and (not notes or t-notes[-1][0]>.22)):
        v["hand"] *= -1
        v["last"] = h.pitch
        notes.append((t,v["hand"]*(.22+.61*h.pitch)))
    v["notes"] = notes = [(at,p) for at,p in notes[-48:] if t-at<9]
    pitch = notes[-1][1] if notes else .52*np.sin(.44*t)
    fresh = np.exp(-(t-notes[-1][0])/.38) if notes else 0.
    # Yesterday travels at half speed against today, then rewinds a bar
    # twice per bar. Only the light's position is remembered.
    look = (4+age%2*2) if reverse else 2+(age%4)*.5
    past = next(((at,p) for at,p in reversed(notes) if at<=t-look),None)
    twin = -past[1] if past else -pitch
    echo = max(split,go*(.85 if flip else .35))
    crease = (.12+.49*low)*f.knob["pleat"]
    fold = crease*np.cos(np.pi*t/(2 if go>.5 else 8))
    # At midnight the map rips from the centre towards both poles.
    # The border changes rod at each fold. The courier cuts a black slot.
    y,front,right = v["y"],v["front"],v["right"]
    now = right==bool(swap ^ reverse)
    u = np.where(now,y,-y if flip else y)
    zig = np.sin((u+fold)*np.pi*(2 if act==2 else 1.5))>0
    seam = (zig==v["lane"]) & (now | (echo>.55))
    if age < 1:
        pitch = (1-2*int(reverse))*(.89*(2*age-age*age))
        twin = -pitch
    point = np.where(now,pitch+.12*(v["bend"]-v["last"]),twin)
    weight = np.where(front,1.,.08*go+.19*split).astype(np.float32)
    date = seam*(.52+.28*low+.18*split)
    wake = band(u-point+.23*np.sign(point),.12+.20*low)
    crash = band(np.abs(u)-1.45*k,.18+.09*split)*max(0.,1-k)
    rip = band(u*(1-2*flip)-1+2.8*sn,.21)*max(0.,1-sn)
    posts = c["date"]*date[:,None]+c["west"]*((wake*(.36+.48*go)+crash*go)*(1-.68*date))[:,None]
    posts += c["east"]*(rip*(.33+.67*go))[:,None]
    for at,p in notes[-5:-1]:
        if go<.5:
            posts += c["east"]*(band(u-p,.042)*np.exp(-(t-at)/3)*.64*now)[:,None]
    hot = max(fresh,h.level)
    dot = band(u-point,.124+.09*hot+.09*split)
    posts *= (weight*(1-band(u-point,.195+.09*hot+.09*split)*np.where(now,1.,echo)))[:,None]
    rgb[v["post"]] = posts
    # Six brass hour marks on the ceiling. On the snare, dawn cuts
    # across them. Underfoot two copies of midnight fly apart on the kick.
    q,top = v["hour"],v["roof"]
    axis = q-f.knob["hours"]
    d = np.abs(axis-6*np.rint(axis/6))
    a = (d if act==1 else axis)+np.where(top,1.,-1.).astype(np.float32)*(fold+v["step"]*.5)
    zone = np.abs(a-np.rint(a))
    broad = .092+.056*low+.044*split
    ink = (zone<broad)*np.where(top,.63+.26*e.air,.39+.5*low)
    sky = np.where(v["face"],1.,.24+.24*go).astype(np.float32)
    sky *= v["face"] | ((top==bool(flip)) & (d<1.8+1.2*split)) | ((split>.5) & (d>1.6))
    hit = band(d-4.15*k,.87+.24*low)*max(0.,1-k)
    cut = band((3-d if swap else d)-4.2*sn,.88)*max(0.,1-sn)
    hat = max(0.,1-5*abs(f.audio.beat-.5))*e.air
    rail = c["east"]*(ink*top+hit*~top*go)[:,None]+c["west"]*(ink*~top+cut*top*go)[:,None]
    rail += c["noon"]*((zone>.405)*top*hat+split*band(d-1.5,.48))[:,None]
    rail += c["date"]*(~top*band(d,.4+.72*e.thump))[:,None]
    rgb[v["rails"]] = rail*sky[:,None]
    # Crossed braces are the hinges of the two dates.
    hinge = v["east"]==bool(swap)
    lace = v["lace"]==hinge
    corner = lace*((v["sun"] == (hinge ^ bool(n//4%2))) | (split>.5))*(.34+.44*low+.18*split)
    rgb[v["end"]] = (c["date"]*hinge[:,None]+c["east"]*(~hinge)[:,None])*corner[:,None]
    build = min(1.,max(0.,s.togo/8))
    rgb *= s.light*(.21+.79*build)*(.88+.21*split)*(1-.2*fresh)
    rgb[v["post"]] += (c["noon"]*now[:,None]+c["east"]*(~now)[:,None]*echo)*(
        dot*weight*(.6+.65*hot+.33*split)*s.hero_light)[:,None]
    rgb *= min(1.,.10+3.5*f.energy)
