"""Boiled-sweet tiddlywinks. Bass presses the raspberry and pistachio
discs flat, a kick springs one up and a snare turns the other edge-on.
The vocal flips the sugar face towards us, a little white glint racing
over it. When the low end breaks loose they hover and spin, strings of
syrup dripping into the saucers. The next lift turns gravity upside down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Candy Flipping", "artist":"What So Not, Jack Blom, Nerve, Alina Pash", "bpm":172.5, "seconds":212}
SWATCHES = {"berry":"#ff0068", "nut":"#98ff29", "sugar":"#fff3fc",
            "jam":"#cb003c", "lime":"#36c826"}
KNOBS = {"bounce":Knob(1,.5,1.35), "syrup":Knob(1,0,1.7)}
PADS = {"flip":Pad("fire","sugar"), "float":Pad("hold","berry")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # The two nearest winks each have a smaller partner across the table.
    posts = np.flatnonzero(cube.posts)
    index = ((x[posts]>0).astype(int)+2*(z[posts]<0))
    i = np.flatnonzero(~cube.posts)
    along = np.where(abs(x[i])<abs(z[i]),x[i],z[i])
    return dict(hero=Hero("voice",255,1140), score=Score(), posts=posts, index=index,
                y=y[posts], offset=(abs(x[posts])-abs(z[posts]))*.51, edge=abs(x[posts])>.91,
                rails=i, along=along, sign=x[i]>0, front=z[i]>.8, near=z[i]>0,
                up=y[i]>0, diag=cube.diagonals[i], shell=abs(y[i])>.9,
                time=0., flight=np.full(4,5.), spin=np.zeros(4), twist=np.zeros(4),
                foot=0, clap=9., kick=9., note=9., face=0, lift=99., count=0,
                pull=0., low=0., fast=0., slow=0., quiet=0., strong=False, start=0)


def add(rgb,i,tone,value):
    j = np.flatnonzero(value>.008)
    if j.size:
        rgb[i[j]] += tone*value[j,None].astype(np.float32)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",255,1140), time=0., lift=99., count=0, low=0.,
                 strong=False, quiet=0., fast=0., slow=0., pull=0., kick=9., clap=9., note=9., start=0)
        v["flight"].fill(5.)
        v["spin"].fill(0.)
        v["twist"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    t = v["time"]
    # No phrase grid. Listen for sustained sub under the vocal, rejecting
    # a solitary kick. Use the short waveform before automatic gain.
    wave = f.audio.wave
    if wave is not None and len(wave)>=64:
        a = np.cumsum(np.asarray(wave).mean(axis=1))
        m = len(a)//10
        sub = float(np.sqrt(np.mean(np.square((a[m:]-a[:-m])/m))))
    else:
        sub = .19*e.rumble
    v["fast"] += (sub-v["fast"])*min(1.,dt*.95)
    v["slow"] += (sub-v["slow"])*min(1.,dt*.105)
    v["low"] += (e.rumble-v["low"])*min(1.,dt*5.)
    bass = float(v["low"])
    strong = v["fast"]>.135 and (v["fast"]>1.34*v["slow"] or v["slow"]>.125)
    v["quiet"] = v["quiet"]+dt if v["fast"]<.085 else 0.
    if v["quiet"]>2.2:
        v["strong"] = False
        v["lift"] = max(v["lift"], 13.)
    if v["slow"]<.074 and v["fast"]<.07:
        v["strong"] = False
    v["lift"] += dt
    if (s.drop or (strong and not v["strong"] and t>5)) and v["lift"]>13:
        v.update(strong=True, count=v["count"]+1, lift=0., start=e.beats)
        v["twist"] += np.pi
    age = v["lift"]
    launch = min(1.,max(0.,(13-age)/3))
    power = min(1.,max(0.,(v["fast"]-.029)*8.5))
    go = max(launch,.32*s.drive+.68*power)
    v["pull"] += (max(launch,float(f.pad["float"].held))-v["pull"])*min(1.,dt*5.)
    hover = v["pull"]
    n = e.beats-v["start"]
    inverted = v["count"]%2==0 and v["count"]>0 and (age<16 or n//16%2)
    move = (n//32+v["count"])%3
    v["kick"] += dt
    v["clap"] += dt
    v["note"] += dt
    v["flight"] += dt
    if e.kick:
        v["foot"] ^= 1
        k = v["foot"]
        v["kick"] = 0.
        v["flight"][k] = 0.
        v["flight"][3-k] = -.23
        v["twist"][k] += np.pi
    if e.snap:
        v["clap"] = 0.
        k = 1-v["foot"]
        v["twist"][k] += np.pi*.5
        if v["flight"][k]>1.3:
            v["flight"][k] = .13
    if h.note or f.pad["flip"].pressed:
        v["face"] ^= 1
        v["note"] = 0.
        v["twist"][v["face"]] += np.pi
        if f.pad["flip"].pressed:
            v["flight"][:] = 0.
            v["twist"] += np.pi
    kick = max(0.,1-v["kick"]*1.38)
    snap = max(0.,1-v["clap"]*1.28)
    voice = max(.64*float(h.level),max(0.,1.-2.1*v["note"]))
    # A ballistic arc, seen in projection as a broad disc, a sliver,
    # and a disc of the opposite flavour. In midair the spin runs free.
    v["spin"] += (v["twist"]-v["spin"])*min(1.,dt*4.5)
    phase = np.clip(v["flight"]/(2.35 if move==0 else 1.78),0,1)
    leap = 4*phase*(1-phase)
    lag = np.array([0.,2.2,3.9,5.5])
    play = min(1.,f.energy*3)
    arc = -.65+1.29*leap*f.knob["bounce"]+.12*np.sin(t*1.6+lag)
    float_y = .21+.28*np.sin(1.62*t+lag)
    mid = np.clip(arc*(1-hover)+hover*float_y,-.71,.74)
    tilt = np.cos(v["spin"]+phase*np.pi*2+hover*(t%8)*np.pi*.75+lag)
    size = .078+abs(tilt)*(.22+.085*bass)+.058*hover
    size[v["face"]] += .115*voice
    i,k = v["posts"],v["index"]
    y = -v["y"] if inverted else v["y"]
    gap = y-mid.astype(np.float32)[k]+v["offset"]*tilt.astype(np.float32)[k]
    radius = size.astype(np.float32)[k]
    berry = ((k%2==0) ^ (tilt[k]<0)) if move!=2 else (k%2==0)
    lit = (abs(gap)<radius)
    light = np.where(k<2,.69+.31*go,.045+.39*go+.19*hover).astype(np.float32)
    gloss = abs(gap-.46*radius)<.048
    # Molten threads end in heavy drops. Each bead starts under its own
    # sweet and accelerates until it strikes the opposite edge.
    fall = ((t*.57+lag*.22)%1)**2
    trail = -gap-radius
    bead = ((mid+.91)*fall).astype(np.float32)[k]
    syrup = (trail>0)&(trail<bead)&v["edge"]
    blob = abs(trail-bead)<.086
    melt = (syrup*.52+blob*.78)*hover*f.knob["syrup"]*(k<2)
    for mask,fruit,dark in ((berry,"berry","jam"),(~berry,"nut","lime")):
        add(rgb,i,c[fruit],mask*lit*light)
        add(rgb,i,c[dark],mask*melt)
    add(rgb,i,c["sugar"],gloss*lit*light*(.29+.67*voice*(k==v["face"])))
    # Saucers squash on the bass. Kick presses one rim, leaving a
    # dark thumbprint. Snare scatters chips across the opposite edge.
    i,d = v["rails"],v["along"]
    top = ~v["up"] if inverted else v["up"]
    side = v["sign"]
    front = v["front"]
    desk = np.where(front,1.,np.where(v["near"],.54,.08)).astype(np.float32)
    if t<15 and not launch:
        desk *= .35+.65*t/15
    which = (side==v["foot"])
    centre = .51+.23*which*kick-.12*bass
    rim = abs(abs(d)-centre)
    width = .128+.18*bass+.043*hover
    plate = ~top & (rim<width) & ((rim>.085*kick) | ~which)
    chips = abs(abs(d)-(.12+.72*min(1.,v["clap"]*1.3)))<.19+.13*snap
    spray = top & chips & (snap>.07 or hover>.2)
    cut = top & front & v["diag"] & (side==v["face"])
    if n//8%2:
        side = ~side
    for mask,fruit in ((side,"nut"),(~side,"berry")):
        add(rgb,i,c[fruit],mask*plate*desk*(.36+.53*go+.38*which*kick))
        add(rgb,i,c[fruit],mask*spray*desk*(.15+.8*snap+.43*hover))
        add(rgb,i,c[fruit],mask*cut*(.3+.66*voice))
    add(rgb,i,c["sugar"],plate*which*(rim<.13)*v["shell"]*kick*.77)
    if hover>.01:
        # Syrup pours into two puddles, each ring rippling out from its
        # own corner. The second catch coats the ceiling.
        pool = (abs(abs(d)-1.+.77*((t*.64)%1))<.155) & (v["near"] | v["shell"])
        add(rgb,i,c["jam"],pool*~top*hover)
        add(rgb,i,c["lime"],pool*top*hover*.83)
    # Unwrap the sweets as the opening vocal comes through. A soft
    # segment folds them back into their papers, keeping the faces lit.
    reveal = .41+.59*min(1.,max(t/20.,launch))
    rgb *= (.16+.84*play)*(.44+.56*go)*s.light*reveal
