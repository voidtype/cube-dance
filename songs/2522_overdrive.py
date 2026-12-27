"""Mitsubitchi's three folded diamonds fitted to a dog clutch. In neutral
they slip past one another. The acid line peels a silver shaving off one
edge per note. As the build squeezes them together only the seams remain.
The kick drives them into mesh on the front, with a row of brass teeth
engaging down the sides. Reverse gear on the second drop, a rocking split
axle on the third, then six interleaved blades in overdrive."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Mitsubitchi - Bobermann Remix", "artist": "The Subs", "bpm": 130.0, "seconds": 210}
SWATCHES = {"copper": "#ff4104", "brass": "#ffac14", "steel": "#fff4ce"}
KNOBS = {"gearing": Knob(1., .4, 1.8), "facet": Knob(1., .6, 1.38)}
PADS = {"shave": Pad("fire", "steel"), "reverse": Pad("toggle", "brass")}
THIRD = 2*np.pi/3


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    return dict(score=Score(), hero=Hero("lead", 470, 1120), x=x,y=y,z=z,
                front=z>.74, back=z<-.74, side=np.abs(z)<=.74,
                time=0., angle=0., shove=0., kick=9., clap=9., cuts=[], pick=0,
                pitch=.5, start=0, low=0., gear=0, teeth=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",470,1120), angle=0., shove=0., kick=9., clap=9.,
                 cuts=[], start=0, low=0., gear=0, teeth=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    if s.drop:
        v.update(start=e.beats, angle=0., shove=0., cuts=[], gear=(s.drops-1)%4)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            entries = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+s.span*.3)
            if entries:
                v["gear"] = (entries-1)%4
    count = e.beats-v["start"]
    shift, swap = count//8%2, count//16%2
    gear, t = v["gear"], v["time"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    hit = np.exp(-v["kick"]/.34)
    snap = np.exp(-v["clap"]/.34)
    v["low"] += (min(1.,e.rumble*1.35)-v["low"])*(1-np.exp(-b/.12))
    bass = v["low"]
    launch = min(1., max(0., (10-s.since)/2))
    drive = max(launch,s.drive)
    mesh = max(launch, min(1.,s.storm*1.22)*drive)
    squeeze = max(0.,1-s.togo/12)
    way = (-1 if gear==1 or (swap and gear==2) else 1)*(-1 if f.pad["reverse"].active else 1)
    if e.kick or s.drop:
        v["shove"] += (.30+.29*mesh)*drive
    step = v["shove"]*(1-np.exp(-b/.16))
    v["shove"] -= step
    v["angle"] += way*f.knob["gearing"]*(step+b*(.10+.15*drive+.21*mesh+.22*(gear==3)*mesh))
    v["teeth"] += b*(.25+1.2*bass)*way
    v["cuts"] = [(a+b,i,d) for a,i,d in v["cuts"] if a+b<.87]
    if h.note or f.pad["shave"].pressed or (h.on and abs(v["pitch"]-h.pitch)>.2 and h.since>.09):
        v["pitch"] = h.pitch
        v["pick"] = (v["pick"]+(-1 if shift else 1))%3
        v["cuts"] = v["cuts"][-3:] + [(0.,v["pick"],.58+.74*h.pitch)]
    x,y,z = v["x"],v["y"],v["z"]
    front, back, side = v["front"],v["back"],v["side"]
    # An independent rear plate runs half a tooth behind. The clutch
    # pushes it through the four depth rails with each kick.
    roll = v["angle"]
    rear = -roll if gear in (1,3) else roll+.48*np.sin(t*.76)
    rock = .48*np.sin(.8*t) if gear==2 or s.scene%2 else .08
    ax = x+rock*(1-z)*.4
    brass, copper, silver = (np.zeros_like(x) for _ in range(3))
    for i in range(3):
        slip = (1-mesh)*(1-squeeze)*.54*np.sin((.38+.14*i)*t+2*i)
        turn = i*THIRD+slip+.24*snap*(i-1)
        a, r = roll+turn, rear+turn
        co = np.where(back,np.float32(np.cos(r)),np.float32(np.cos(a)))
        si = np.where(back,np.float32(np.sin(r)),np.float32(np.sin(a)))
        along, across = y*co+ax*si, ax*co-y*si
        if gear==3 and mesh>.5:
            along = np.abs(along)
        length = 1.01+.14*hit+.075*bass
        width = (.315+.073*drive+.085*bass+.078*launch)*f.knob["facet"]
        if gear==3 and mesh>.5:
            width *= .60
        d = np.abs(along-length)*.52+np.abs(across)-width
        face = np.clip(.5-d*35,0,1)
        # Claps split the metal open along its centre fold.
        seam = np.abs(across)
        face *= seam > .145*snap
        face *= front*np.float32(.51+.27*drive+.22*launch)+back*np.float32(.46*drive*(i==(count//2)%3))
        face *= 1-.82*squeeze
        if s.calm>5 and not launch:
            face *= (i==v["pick"])*.52
        np.maximum(copper,face*(.49+.51*(across>0)),out=copper)
        ridge = (seam < .055+.085*hit)*(along>.25)
        np.maximum(brass,face*ridge+.62*front*(np.abs(d)<.03+.033*snap)*(along>0),out=brass)
        for age,j,pace in v["cuts"]:
            if j==i:
                line = np.clip((.094-np.abs(d-age*pace))*33,0,1)
                np.maximum(silver,line*(along>.18)*front*(1-age/.87)**.65,out=silver)

    # A toothed drive shaft. Bass changes tooth length. Backbeat throws
    # the collar out towards the viewer, hats light the alternate gaps.
    depth = z if not shift else z*np.sign(x*y)
    tooth = (depth*(2.3+swap)+v["teeth"])%1.
    collar = np.abs(depth+.7-2.35*v["clap"])<.21
    kick = np.abs(depth-.82+2.45*v["kick"])<.25
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3)
    copper += side*(tooth<.115+.23*bass)*drive*(.41+.31*bass)
    brass += .78*side*drive*(kick+.74*collar+.48*hat*(tooth>.8))
    if s.since<2:
        brass += front*(np.abs(np.hypot(x,y)-1.38+.22*s.since)<.09)*.76
    light = s.light*(1-.69*squeeze)*(.86+.17*launch)
    base = (1-.87*silver)*np.float32(light)
    silver *= 1.21*s.hero_light
    for channel in range(3):
        metal = c["copper"][channel]*copper+c["brass"][channel]*brass
        rgb[:,channel] += metal*base+c["steel"][channel]*silver
    rgb *= min(1.,.18+3*f.energy)
