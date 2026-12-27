"""Imagine. A singer plays with a packing case. Her syllables peel back pink
paper tabs. Fold the lid one way and it's a crenellated fort, fold it the other
and it's a racing car, turn it over and it's a red-hot stove. On the chorus
the tabs become fins and peach exhaust lifts the whole box. The booster pair
separates on the second flight and the third coasts under a little paper moon.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Imagine - Asylum Remix", "artist": "Shola Ama", "bpm": 128.59, "seconds": 339}
SWATCHES = {"card": "#c36b29", "tape": "#ffbd73", "paper": "#ff2884",
            "peach": "#ff7950", "pilot": "#fff1cd", "coal": "#ed260c"}
KNOBS = {"flaps": Knob(1,.45,1.55), "jets": Knob(1,.3,1.55)}
PADS = {"launch": Pad("fire","peach"), "new toy": Pad("fire","paper")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    front = z>0
    across = abs(x)<abs(z)
    rail = np.flatnonzero(cube.rails)
    post = np.flatnonzero(cube.posts)
    seam = np.flatnonzero(cube.corners & front)
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    return dict(hero=Hero("voice",290,925), score=Score(), rail=rail, post=post, seam=seam,
                high=y[rail]>0, u=np.where(across,x,z)[rail], lane=lane[rail],
                lip=front[rail]&across[rail], depth=~across[rail],
                side=np.sign(x[post]), near=front[post], height=y[post],
                crease=lane[post], cross=cube.diagonals[seam], corner=np.sign(x[seam]*y[seam]), lid=y[seam]>0,
                note=9., pitch=.5, n=0, kick=9., clap=9., flight=99., time=0.,
                heat=0., motor=0., toy=0, turn=1, trip=0, latch=False,
                tail=np.zeros((cube.n,3),np.float32))


def ink(rgb, index, colour, value):
    j = np.flatnonzero(value>.01)
    i, a = index[j], value[j].astype(np.float32)
    for ch in range(3):
        rgb[i,ch] += colour[ch]*a


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,925), note=9., n=0, kick=9., clap=9., flight=99.,
                 time=0., heat=0., motor=0., toy=0, turn=1, trip=0, latch=False)
        v["tail"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    phrase = f.track.phrase if f.track else None
    chorus = phrase and phrase.kind=="chorus"
    if not chorus:
        v["latch"] = False
    launch = (not v["latch"] and (e.beat or e.kick or s.drop) and f.energy>.10) if chorus else (not phrase and s.drop)
    if launch:
        v["latch"] = True
        v["trip"] += 1
        if phrase:
            v["trip"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.16)
    v["flight"] = 0. if launch or f.pad["launch"].pressed else v["flight"]+b
    if f.pad["new toy"].pressed:
        v["toy"] += 1
    v["kick"] = 0. if e.kick or launch else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["turn"] *= -1
    v["note"] += b
    if h.note or (h.on and v["note"]>.32 and abs(h.pitch-v["pitch"])>.2):
        v.update(note=0., pitch=h.pitch, n=v["n"]+1)
    v["time"] += b
    v["heat"] += (e.rumble-v["heat"])*(1-np.exp(-b/.17))
    age, trip = v["flight"], v["trip"]
    boost = np.clip((10-age)/2,0,1)
    go = max(s.drive,boost)
    low, t, clap, k = v["heat"], v["time"], v["clap"], v["kick"]
    v["motor"] += b*(.43+1.48*low+.55*go)
    motor = v["motor"]
    block = e.beats//8
    game = (s.scene+v["toy"]+trip)%3
    orbit = age<10 or (chorus and age<32)
    note = max(np.exp(-v["note"]/.48),h.level)
    fold = f.knob["flaps"]*( .19+.16*note+.14*v["pitch"])
    i, u, top, lip = v["rail"],v["u"],v["high"],v["lip"]
    edge, lane = abs(u), v["lane"]
    rim = np.where(lip,1.,np.where(v["depth"],.14+.085*go,.08))
    j, y, near, side = v["post"],v["height"],v["near"],v["side"]
    # Packing tape is broken at the folds, diagonal stitches tie opposite corners.
    seam = v["seam"]
    fasten = v["cross"]==(v["corner"]==v["turn"])
    if orbit:
        joins = v["lid"]==(age>1.5)
    elif game==2:
        joins = v["corner"]==(-1)**(block%2)
    else:
        joins = v["lid"]==(game==0)
    ink(rgb,seam,c["tape"],joins*fasten*(.42+.36*go))
    ink(rgb,seam,c["paper"],joins*(~fasten)*e.crack*.62)
    # The kick pushes a pair of creases up the cardboard. Claps rip the
    # seal from alternate ends and the hats flick the peeled ends behind it.
    line = y+1-min(2.5,k*2.9)
    ink(rgb,j,c["tape"],(abs(line)<.18)*near*go*max(0.,1-k))
    split = u*v["turn"]+.85-clap*2.7
    ink(rgb,i,c["pilot"],(abs(split)<.19)*top*rim*max(0.,1-clap)*go)
    ink(rgb,i,c["paper"],(abs(split-.39)<.16)*v["depth"]*top*e.air*go)
    if not orbit:
        # Fort. The drawbridge lifts one tooth on each bass accent.
        if game==0:
            crenel = np.cos((14 if block%2 else 19)*u+.18*lane)>.09-.46*low
            ink(rgb,i,c["card"],crenel*top*rim*(.74+.18*go))
            gate = abs(u)<.16+.41*low
            ink(rgb,i,c["tape"],gate*(~top)*lip*(.38+.39*e.thump))
            tower = (y>.27-.31*low)&(y<.82)
            ink(rgb,j,c["card"],near*tower*(.7+.27*go))
            ink(rgb,j,c["coal"],near*(abs(y+.52-.23*np.sin(t))<.116)*(.44+.5*low))
        # Car. The front fenders rock against each other; the wheels are
        # little black hubs with a pair of moving reflectors around each.
        elif game==1:
            hub = abs(edge-.54)
            ink(rgb,i,c["card"],(~top)*rim*(hub<.27)*(hub>.09)*.94)
            spin = u*14+motor*4*np.sign(u)
            ink(rgb,i,c["peach"],(~top)*rim*(hub<.26)*(np.cos(spin)>.3)*go)
            bumper = abs(y+.33-.24*side*np.sin(motor))
            ink(rgb,j,c["card"],(bumper<.19+.21*low)*near*.95)
            ink(rgb,j,c["pilot"],(bumper<.085)*near*(.44+.44*e.thump))
            ink(rgb,i,c["coal"],top*rim*(abs(u-.26*np.sin(motor))<.13+.24*low)*.87)
        else:
            # Hob. Four simmering rings, steam lifting the lid on the snare.
            burner = abs(edge-.42)
            ink(rgb,i,c["coal"],(burner<.12+.16*low)*(~top)*rim*.91)
            ink(rgb,i,c["peach"],(burner<.092)*(~top)*rim*(.55+.43*low))
            steam = np.cos(y*9-3*motor+side+v["crease"])>.4
            ink(rgb,j,c["card"],steam*near*(.57+.42*go))
            ink(rgb,i,c["card"],top*rim*(edge<.41-.29*e.crack)*.78)
        # Two paper tabs turn back with each syllable. The blunt outer edge
        # leaves a sharp cream crease that stays for the length of the vowel.
        hinge = edge-(.84-fold*(1+.17*np.sign(u)*(-1)**v["n"]))
        tab = (hinge>0)&(edge<.85)&top&lip
        crease = (abs(hinge)<.083)&top&lip
    else:
        # Fold lid to floor. The same two tabs now splay as fins.
        drop = min(1.,age*2.4)
        fin = 1-1.78*drop+.17*np.sin(2*motor)
        ink(rgb,j,c["paper"],(abs(y-fin)<.15+.34*fold)*near*.85)
        # Booster separation and the last weightless tumble.
        stage = age if trip!=2 else age*1.8+side*.62
        rise = -.84+1.68*np.minimum(1.,stage*.41)
        if age>3:
            rise = .33+.36*np.cos(age*1.4+side*(trip-1))
        body = abs(y-rise)
        ink(rgb,j,c["card"],near*(body<.34+.1*low)*.91)
        ink(rgb,j,c["tape"],near*(abs(body-.29)<.065)*.84)
        exhaust = np.sin(u*8+lane*1.8+motor*3)
        plume = (edge<.23+.27*low+.2*boost+.185*exhaust)*f.knob["jets"]
        ink(rgb,i,c["coal"],(~top)*plume*rim*1.08)
        ink(rgb,i,c["peach"],(~top)*plume*rim*(.38+.58*e.thump+.2*boost))
        ink(rgb,i,c["pilot"],(~top)*(abs(edge-.22-.065*lane)<.043+.063*low)*lip*.85)
        sparks = np.cos(11*y+motor*4+side)>.47
        ink(rgb,j,c["peach"],sparks*(~near)*(y<.32)*(.105+.54*boost))
        if trip>=3:
            moon = abs(u-.55*np.cos(age*.44))
            ink(rgb,i,c["pilot"],(moon<.23)*top*lip)
        hinge = edge-(.69-.46*fold)
        if trip>=3:
            hinge = u+.48*np.cos(age*.44)
        tab = (abs(hinge)<.145)&top&lip
        crease = (abs(hinge)<.068)&top&lip
    build = np.clip(s.togo/8,0,1)
    rgb *= max(boost,s.light*(.2+.8*build))*(1-.21*note)
    ink(rgb,i,c["paper"],tab*(.63+.54*note)*s.hero_light)
    ink(rgb,i,c["pilot"],crease*(.39+.76*note)*s.hero_light)
    rgb *= min(1.,.18+3.8*f.energy)
    v["tail"] *= np.exp(-b/.10)
    np.maximum(rgb,v["tail"],out=rgb)
    v["tail"][:] = rgb
