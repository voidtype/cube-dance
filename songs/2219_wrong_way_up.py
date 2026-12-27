"""Where's Your Head At. A basalt head grinds around a mossy socket
one quarter-turn at a time. The orange eyes follow the riff but the jaw
keeps yelling long after the neck has stopped. The drop knocks it loose.
It bounces, eyes open, from floor to roof, then jams sideways. The second
throw spins backwards. The last one turns it upside down with every bounce."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Where's Your Head At", "artist": "Basement Jaxx", "bpm": 127.84, "seconds": 283}
SWATCHES = {"basalt": "#69808c", "moss": "#88bc26", "eye": "#ff4900",
            "fang": "#ffe4ac", "throat": "#ec1500", "iris": "#ffb50a"}
KNOBS = {"glare": Knob(1.,.5,1.5), "jaw": Knob(1.,.55,1.38)}
PADS = {"toss": Pad("fire","eye"), "twist": Pad("fire","moss")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Four units around a square. Keep the face in the picture even when
    # its chin is almost touching its eyes.
    m = np.maximum(abs(x),abs(y))
    p = np.where(abs(y)>=abs(x),np.where(y>0,.5*x/m,2-.5*x/m),
                 np.where(x>0,1-.5*y/m,3+.5*y/m))
    flat = cube.posts | cube.corners | (cube.rails & (abs(x)<abs(z)))
    front = np.flatnonzero(flat & (z>0))
    rear = np.flatnonzero(flat & (z<0))
    neck = np.flatnonzero(~flat)
    lane = np.empty(cube.n,np.float32)
    for part in cube.runs:
        lane[part] = cube.rng.uniform(-1,1)
    return dict(hero=Hero("lead",315,925), voice=Hero("voice",185,570), score=Score(),
                front=front, p=p[front], low=m[front]<.93, face=lane[front],
                rear=rear, q=p[rear], neck=neck, z=z[neck], side=x[neck]>0,
                top=y[neck]>0, grain=lane[neck], rock=cube.rng.random(cube.n).astype(np.float32),
                k=9., crack=9., shout=9., riff=9., air=99., aim=0., angle=0.,
                origin=0., start=0, drop=0, eye=1, pitch=.5, jaw=0., lowend=0.,
                stone=np.zeros((cube.n,3),np.float32))


def paint(rgb,i,colour,w):
    lit = np.flatnonzero(w>.01)
    rgb[i[lit]] += w[lit,None]*colour


def smooth(x):
    x = max(0.,min(1.,x))
    return x*x*(3-2*x)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(k=9., crack=9., shout=9., riff=9., air=99., aim=0., angle=0.,
                 origin=0., start=0, drop=0, eye=1, pitch=.5, jaw=0., lowend=0.,
                 hero=Hero("lead",315,925), voice=Hero("voice",185,570))
        v["stone"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    voice = v["voice"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats, drop=s.drops)
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["drop"] = max(s.drops,sum(p.kind=="chorus" and
                (not j or seq[j-1].kind!="chorus") for j,p in enumerate(seq)
                if p.time <= (f.track.elapsed or 0)))
    n,number = e.beats-v["start"],v["drop"]
    launch = s.drop or f.pad["toss"].pressed
    v["air"] = 0. if launch else v["air"]+b
    t = v["air"]
    v["k"] = 0. if e.kick or launch else v["k"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    v["shout"] = 0. if voice.note else v["shout"]+b
    v["riff"] += b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.16 and v["riff"]>.23):
        v.update(eye=-v["eye"], pitch=h.pitch, riff=0.)
    v["lowend"] += (e.rumble-v["lowend"])*(1-np.exp(-b/.12))
    bass,k,r = v["lowend"],v["k"],v["crack"]
    heavy = max(0.,1-k/.75)
    snap = max(0.,1-r/.57)
    note = max(np.exp(-v["riff"]/.32),.5*h.level)
    yell = max(np.exp(-v["shout"]/.43),voice.level)
    v["jaw"] += (yell-v["jaw"])*(1-np.exp(-b/(.042 if yell>v["jaw"] else .18)))
    jaw = v["jaw"]
    burst = smooth((10-t)/2)
    drive = max(s.drive,burst)
    flip = 1-2*(n//8%2)
    act = (n//32+number)%3
    # Each bounce takes two beats. Chin strikes first. The face runs
    # down both sides at once, compresses, then rebounds into the roof.
    if launch:
        v["origin"] = round(v["angle"])
    if t<8 and f.pad["twist"].pressed:
        v["origin"] += 1
    if t<8:
        lap = int(t/2)
        phase = t%2
        fall = (phase if phase<1 else 2-phase)**2
        squish = max(0.,1-abs(phase-1)*4)
        if number>=3:
            spin = 2*(lap+smooth((phase-1.08)/.85))
        elif number==2:
            spin = -lap-smooth((phase-.97)/.93)
        else:
            spin = smooth((t-5.35)/1.65)
        v["aim"] = v["angle"] = v["origin"]+spin
    else:
        fall = squish = 0.
        if e.beat and n%8==0 and n and drive>.38:
            # Give the audience a long straight look between wrong turns.
            if n%32==0 or (not number and n%16==0):
                v["aim"] = round(v["aim"]/4)*4
            elif number or n%32==24:
                v["aim"] += flip if act==0 else (-1 if act==1 else 1)
        if f.pad["twist"].pressed:
            v["aim"] += 1
        v["angle"] += (v["aim"]-v["angle"])*(1-np.exp(-b/.27))
    roll = v["angle"]+.045*(bass-.45)*flip+.036*snap*v["eye"]
    # Nape of the neck. Kick drives a vertebra forward, snare strips
    # moss from the upper ridges, offbeat hats scatter the chips.
    i,z = v["neck"],v["z"]
    upper = v["top"] ^ bool(n//16%2)
    u = z+.09*v["grain"]
    thrust = np.where(upper,u-1.05+2.52*r,u+1.05-2.67*k)
    chip = np.clip((.322-abs(thrust))*10,0,1)
    paint(rgb,i,c["basalt"],chip*drive*.92)
    moss = (np.cos(8*u+4*bass)>.59)&(v["side"]==bool(n//8%2))
    paint(rgb,i,c["moss"],moss*drive*(.25+.75*burst)*(.43+.37*bass)*(1-chip))
    hat = min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.5)*5)
    paint(rgb,i,c["fang"],(v["rock"][i]>.89)*upper*hat*.69)
    if burst:
        paint(rgb,i,c["eye"],(abs(u+1-2*fall)<.34)*burst)
    # The hollow socket retains the last imprint of the skull.
    i = v["rear"]
    q = abs((v["q"]-v["aim"]+2)%4-2)
    ring = abs(q-.54-.24*bass)
    paint(rgb,i,c["moss"],(ring<.075)*drive*.48*(.24+.76*burst))
    paint(rgb,i,c["throat"],(abs(q-1.49)<.16)*burst*.89)
    # Brows rush apart with the snare. The eyes move together on pitch
    # changes. Each new attack switches which one looks at the crowd.
    i,p = v["front"],v["p"]
    signed = (p-roll+2)%4-2
    d = abs(signed)
    gaze = .247+.125*(v["pitch"]-.5)+.036*note*v["eye"]
    centre = gaze+(1.57-gaze)*fall
    gap = d-centre
    brow = abs(gap-.25-.28*snap)
    ridge = (brow<.072+.042*drive)&(d<1.55)
    chisel = np.sin(37*d+v["face"]*2+3*bass)>.0
    paint(rgb,i,c["basalt"],ridge*(.10+.59*chisel))
    lichen = (abs(d-1.11-.25*flip*bass)<.065+.086*drive)&(~ridge)
    paint(rgb,i,c["moss"],lichen*(.32+.54*v["rock"][i])*(.44+.56*drive))
    # Jawbone kicks upwards, leaving rows of broken teeth in its wake.
    chin = 2-d
    length = min(.79,(.173+.16*jaw+.092*heavy+.11*burst)*f.knob["jaw"])
    length = min(length,1.825-centre)
    bone = (abs(chin-length-.086)<.047+.051*drive)
    paint(rgb,i,c["basalt"],bone*(.37+.54*heavy))
    stone = v["stone"]
    stone += (rgb-stone)*(1-np.exp(-b/(.045 if t<.27 else .098)))
    rgb[:] = stone
    rgb *= s.light*(.16+.84*min(1.,s.togo/8))*(1-.27*note)
    # The mouth stays in black relief even at peak level. At full shout
    # the centre drops out and only the teeth and red gum line remain.
    cut = (chin<length+.045)|(abs(gap)<.186+.045*burst)
    rgb[i[cut]] = 0
    hot = s.hero_light*(.45+.55*min(1.,s.togo/7))
    mouth = chin<length
    teeth = (np.cos(signed*(35+7*(act==2)))>.02)&mouth
    upper_lip = v["low"] ^ bool(n//16%2)
    teeth &= upper_lip | (jaw<.27) | (chin<.175)
    inside = mouth & (~teeth) & ((chin>.59*length*jaw)|upper_lip)
    paint(rgb,i,c["throat"],inside*hot*(.52+.46*jaw))
    paint(rgb,i,c["fang"],teeth*hot*(.40+.46*jaw+.14*burst))
    look = (np.sign(signed)==v["eye"])
    radius = (.106+.029*note+.032*burst+.038*squish)*f.knob["glare"]
    eyes = abs(gap)<radius
    glint = abs(gap-.068*(v["pitch"]-.5))<radius*.39
    paint(rgb,i,c["eye"],eyes*hot*(.78+.22*note))
    paint(rgb,i,c["iris"],eyes*glint*hot*(.34+.33*note+.25*burst))
    paint(rgb,i,c["fang"],eyes*glint*hot*look*note*.85)
    rgb *= min(1.,.15+3.5*f.energy)
