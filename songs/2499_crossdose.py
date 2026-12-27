"""Antidote in two opposed syringes. The left pulls in blue serum as the right fills with
red venom. The riff drives a white block into the front glass with each new note.
At the first drop the dose forks through the floor and comes back up the other side.
The next shot turns the other syringe upside down and the two fire across opposite rails.
On the last release both jets split, collide and shatter into little double doses."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Antidote - Knife Party Dub", "artist": "Swedish House Mafia, Knife Party", "bpm": 128.0, "seconds": 367}
SWATCHES = {"serum": "#00baff", "glass": "#ccfaff", "toxin": "#ff1531", "cut": "#ff582b"}
KNOBS = {"bore": Knob(1., .5, 1.5), "pressure": Knob(1., .45, 1.8)}
PADS = {"inject": Pad("fire", "serum"), "invert": Pad("toggle", "cut")}


def setup(cube):
    a = Place(cube)
    x, y, z = cube.xyz01.T
    # Distances through the plumbing from the two front tips, including the return at the back.
    paths = np.stack([x + y + 1-z, 2-x-y + 1-z, np.minimum(x+y, 2-x-y)+1-z])
    front = np.flatnonzero(z > .86)
    face = (np.arctan2(a.y[front], a.x[front])*4/np.pi+.5) % 8
    barrels = []
    for side in (False, True):
        i = np.flatnonzero(cube.posts & (z>.7) & ((x>.5)==side))
        u = (y[i]-.08)/.84
        barrels.append((i, u, (u*8 % 1 < .70)))
    return dict(h=Hero("lead",300,880), score=Score(), barrels=barrels, paths=paths,
                stamp=[front[face.astype(int)==j] for j in range(8)], hat=np.flatnonzero(cube.rails & (abs(x-.5)>abs(z-.5)) & (abs(7*z-np.rint(7*z))<.11)), rail=np.where(abs(x-.5)<abs(z-.5),x,z),
                high=y>.5, pipes=~(cube.posts & (z>.7)), 
                power=np.where(z>.8, 1., np.where((a.lane<.47)&(z>.06), .49, .085)).astype(np.float32), phase=(a.lane*.095).astype(np.float32),
                needle=np.array([.22,.12]), marks=np.zeros(8,np.float32), pitch=0., note=8.,
                start=0, stage=0, shot=99., kick=9., clap=9., t=0., mass=0., pick=0, count=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",300,880), shot=99., kick=9., clap=9., stage=0, count=0, t=0.)
        v["marks"].fill(0)
    h = v["h"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, stage=s.drops)
        if f.track and f.track.phrase:
            v["stage"] = max(1,sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                                  for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1))
    fire = s.drop or f.pad["inject"].pressed
    v["shot"] = 0. if fire else v["shot"]+b
    v["kick"] = 0. if fire or e.kick else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    n = e.beats-v["start"]
    rush = min(1., max(0., (12-v["shot"])/3))
    go = max(rush,s.drive)
    v["mass"] += (e.rumble-v["mass"])*(1-np.exp(-b/.16))
    bass = v["mass"]
    v["t"] += b*(.12+.23*go+.34*bass)*(-1 if f.reverse else 1)
    stage = v["stage"]
    flip = (n//8%2 == 1) ^ f.pad["invert"].active
    scene = (s.scene + max(0,stage-1))%4
    pair = stage>=2 or n//16%2
    mode = 2 if scene==2 else int(flip and pair)
    path = v["paths"][mode]
    pressure = f.knob["pressure"]
    active = .17+.83*min(1.,f.energy*3.8)

    # Blood clots have a ragged trailing edge. The low end stretches each one,
    # the snare cuts a clean bright fracture from the middle of both crossbars.
    d = path+v["phase"]
    u = d*(1.35 if scene!=3 else 2.45)+v["t"]
    if scene==1:
        u = np.where(v["high"],u,u-2*v["t"])
    clot = abs(u-np.rint(u))
    sick = np.clip((.063+.056*bass+.012*go-clot)*36,0,1)
    sick *= v["power"]*v["pipes"]*(.33+.42*go+.16*bass)*(1-.83*rush)
    cut = abs(v["rail"]-.5)-.71*v["clap"]
    crack = (abs(cut)<.135)*max(0.,1-v["clap"])*v["power"]*f.cube.rails*(v["high"]==bool((n//2)%2))
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*e.air

    # Each kick forces a bolus along the pipes. Later a non-return valve
    # catches it halfway, then a second smaller packet follows the first.
    age = v["kick"]
    dist = min(1.45,age*2.55)*pressure if scene==3 else age*2.32*pressure
    lag = .21+dist-path
    width = (.19+.065*bass+.075*rush)*f.knob["bore"]
    if scene==2:
        lag = np.where(lag>.45,lag-.60,lag)
    shot = (lag>0)*(lag<width)*max(0.,min(1.,(1.24-age)*3))
    # A sustained opening volley, linked to the plunger even when the drums stop.
    stream = (path*(1.1+.45*(stage>=3))-v["shot"]*pressure) % 1
    jet = np.maximum(shot*(.45+.55*go), rush*(stream<.32))
    jet *= v["pipes"]*v["power"]
    head = jet*((abs(lag-.05)<.045) | ((stream<.085)&(rush>.5)))*.55
    head[v["hat"]] += v["power"][v["hat"]]*hat
    for ch in range(3):
        red = sick*c["toxin"][ch]+crack*c["cut"][ch]
        rgb[:,ch] += red*(1-.95*jet)+jet*c["serum"][ch]+head*c["glass"][ch]
    build = max(0.,min(1.,1-s.togo/16))
    rgb *= s.light*(1-.84*build)

    # The graduation marks stay still as the pistons change direction.
    for j,(i,u,scale) in enumerate(v["barrels"]):
        inverted = j and (stage>=2 or f.pad["invert"].active)
        y = 1-u if inverted else u
        loaded = .17+.32*h.held+.38*build+.11*np.sin(v["t"]+3*j)
        pumped = .13+.19*((3-n+(2*j if pair else 0))%4)+.13*bass
        goal = loaded*(1-go)+pumped*go
        if v["shot"]<1:
            goal = max(.06,.96-1.8*v["shot"])
        v["needle"][j] += (goal-v["needle"][j])*(1-np.exp(-b/.115))
        tip = v["needle"][j]
        liquid = (y<tip)*scale*(.53+.23*go)
        tint = "toxin" if j and not (pair or rush) else "serum"
        rgb[i] += liquid[:,None]*c[tint]*s.hero_light
        rgb[i] += (abs(y-tip-.045)<.039)[:,None]*c["glass"]*s.hero_light

    # Opposing stamps hit the glass. A held pitch keeps its own block lit.
    v["note"] += b
    v["marks"] *= np.exp(-b/.235)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["note"]>.26):
        v.update(note=0.,pitch=h.pitch,count=v["count"]+1)
        pos = (0,4,2,6,1,5,7,3)[v["count"]%8]
        v["pick"] = (pos+2*scene+int(flip))%8
        v["marks"][v["pick"]] = 1.
        if stage>=3 and go>.5:
            v["marks"][v["pick"]^4] = .73
    if h.on:
        v["marks"][v["pick"]] = max(v["marks"][v["pick"]],h.level*.68)
    for j in np.flatnonzero(v["marks"]>.045):
        i, mark = v["stamp"][j], v["marks"][j]
        rgb[i] = rgb[i]*(1-mark)+mark*(.64*c["glass"]+.22*c["serum"])*s.hero_light
    rgb *= active
    f.light("inject",c["serum"],.23+.77*v["needle"][0])
