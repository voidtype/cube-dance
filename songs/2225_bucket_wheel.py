"""The Machine. A bucket excavator hangs from a pin high above the pit.
The motor winds up in bass jolts, cutting dark bites in a clay bank. A metallic
note loads one yellow bucket, the clap dumps the spoil down the other side.
On the drop the whole boom swings upright to eat a front post. On the return
the machine bores from above, then both banks are fed into the wheel at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Machine", "artist": "BlackGummy", "bpm": 128.0, "seconds": 180}
SWATCHES = {"clay":"#ac3910", "bucket":"#ffcb00", "sodium":"#ff6500",
            "steel":"#9bacc0", "edge":"#fff9bd"}
KNOBS = {"gearing":Knob(1.,.32,1.8), "scoop":Knob(1.,.55,1.45)}
PADS = {"reverse":Pad("toggle","bucket"), "dump":Pad("fire","sodium")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    face = (z>.75)
    i = np.flatnonzero(face)
    # Teeth turn in angle, but the bank is cut in straight, equal bites.
    a = (np.arctan2(x[i],-y[i])*(4/np.pi)).astype(np.float32)
    outside = np.maximum(abs(x[i]),abs(y[i]))>.90
    j = np.flatnonzero(~face & (abs(z)<.75))
    m = np.flatnonzero(cube.posts & (z<0))
    return dict(score=Score(), hero=Hero("lead",286,565),
                wheel=(i,a,outside,cube.diagonals[i],x[i],y[i]),
                belt=(j,(1-z[j])*.5, y[j]>0,x[j]>0), tip=(m,y[m],x[m]>0),
                start=0, spin=0., motor=0., load=0., clock=0., kick=8., dump=8.,
                note=8., pitch=.5, tooth=0, chosen=1, swing=0., bank=1., bites=0, flips=0)


def paint(rgb,i,tone,value):
    on = np.flatnonzero(value>.006)
    if on.size:
        rgb[i[on]] += tone*value[on,None]


def arc(a):
    return a-8*np.rint(a/8)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",286,565),start=0,spin=0.,motor=0.,load=0.,
                 clock=0.,kick=8.,dump=8.,note=8.,swing=0.,bites=0,flips=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, swing=0. if s.drops%2 else 4., bites=0, bank=1. if s.drops%2 else -1.)
    n = e.beats-v["start"]
    act = (s.scene+max(0,s.drops-1))%3
    roar = min(1.,max(0.,(12-s.since)/3))
    dig = max(roar,s.drive)
    quiet = bool(f.track and f.track.phrase and f.track.phrase.kind in ("intro","outro"))
    if quiet and not roar:
        dig *= .18
    build = min(1.,max(0.,1-s.togo/10))
    v["clock"] += b
    v["kick"] += b
    v["dump"] += b
    v["note"] += b
    way = (-1 if (n//16%2) ^ f.pad["reverse"].active else 1)
    if e.kick or s.drop:
        v["kick"] = 0.
        v["bites"] = (v["bites"]+1)%8
        v["motor"] += (.22+.24*dig)*way
    dump = f.pad["dump"].pressed
    if e.snap or dump:
        v.update(dump=0., flips=v["flips"]+1)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.27) or s.drop:
        v.update(note=0.,pitch=h.pitch,tooth=(v["tooth"]+way)%8)
        v["motor"] += .22*way
    v["load"] += (e.rumble-v["load"])*(1-np.exp(-b/.13))
    load = v["load"]
    turn = v["motor"]*(1-np.exp(-b/.19))
    v["motor"] -= turn
    v["spin"] = (v["spin"]+f.knob["gearing"]*(turn+way*b*(.08+.39*load+.18*dig)))%8
    # Boom starts below the DJ. First it slews one quarter turn, then
    # steps between banks, over the top on every second excavation.
    high = s.drops%2==0 and bool(s.drops)
    side = v["bank"]*(-1 if n//8%2 else 1)
    target = side*(2 if act!=2 else 2.85) if s.drops and dig>.42 else .48*side
    if s.since<1.6:
        target = side*2*min(1.,.22+s.since*.85)
    if high:
        target = 4-target
    gap = target-v["swing"]
    gap -= 8*round(gap/8)
    v["swing"] += gap*(1-np.exp(-b/(.26 if roar else .75)))
    swing = v["swing"]+.17*way*load
    k,t = v["kick"],v["dump"]
    thud = max(0.,1-k/.8)
    fall = max(0.,1-t/1.16)
    hot = max(np.exp(-v["note"]/.53),h.level*.78)
    light = (.33+.55*dig+.23*roar)*(1-.78*build)*s.light
    i,a,out,lace,x,y = v["wheel"]
    d = arc(a-swing)
    # Black rectangular scoops in the earth below the wheel. A fresh
    # stratum under the old one after the eighth kick.
    wall = np.where(abs(x)>abs(y),y,x)
    steps = np.floor((wall+1)*5)
    front = v["bites"] if side>0 else 8-v["bites"]
    soil = (abs(d)<1.55) & ((steps>=front) if side>0 else (steps<=front))
    paint(rgb,i,c["clay"],soil*(~out | lace)*(.61+.36*load)*light)
    # The outer lip and the steel back of each bucket are separate strips.
    # In the third cut a second jaw bites from the far side of the same wheel.
    extent = 1.03+.78*dig+.28*roar+.15*load
    reach = abs(d)<extent
    if act==2 and dig>.6:
        reach |= abs(d)>3.08
    u = arc(a-v["spin"])
    tooth = u-np.rint(u)
    wide = f.knob["scoop"]*(.155+.055*load)
    blade = reach & (abs(tooth)<wide) & ~lace
    lip = blade & (tooth*way>wide-.098)
    web = reach & ~out & ~lace & (abs(tooth)<wide+.105)
    paint(rgb,i,c["steel"],web*(.24+.29*load)*light)
    paint(rgb,i,c["bucket"],blade*(.72+.35*out)*light)
    paint(rgb,i,c["edge"],lip*light*.92)
    # A pivot with a solid diagonal pin and a striped counterweight.
    boom = arc(d-3.05*side)
    arm = (abs(boom)<.4+.46*dig)&(out | lace)
    paint(rgb,i,c["sodium"],arm*(.58+.42*thud)*light)
    paint(rgb,i,c["steel"],(abs(boom)<.28)*(.55+.5*thud)*light)
    paint(rgb,i,c["bucket"],(abs(d)>3.62)*dig*(abs(tooth)<.24)*light)
    # Kick drives the ram into the cut. Clap spits a cascade out behind it.
    ram = abs(d+side*(2.18-1.88*thud))<.38
    paint(rgb,i,c["sodium"],ram*thud*light*(.28+.72*dig))
    tail = abs(arc(d-side*(.45+2.9*min(1.,t))))
    paint(rgb,i,c["edge"],(tail<.43)*fall*(.32+.68*out)*light*(.12+.88*dig))
    j,z,top,right = v["belt"]
    # Spoil conveyor underfoot, hydraulic cylinders overhead.
    belt = z*5-v["spin"]*.52
    track = (abs(belt-np.rint(belt))<.19) & ~top
    paint(rgb,j,c["clay"],track*(.13+.81*load)*dig*light)
    piston = abs(z-(.18+.68*thud))<.165
    paint(rgb,j,c["bucket"],piston*top*(.1+.84*dig)*light)
    paint(rgb,j,c["sodium"],(abs(z-.06-.78*t)<.165)*~top*fall*light*dig)
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*4)
    paint(rgb,j,c["steel"],top*(abs(z-.4)<.18)*hat*light)
    j,y,right = v["tip"]
    cascade = abs(y-1+2.25*t)
    paint(rgb,j,c["sodium"],(cascade<.46)*(right==bool(v["flips"]%2))*fall*light)
    paint(rgb,j,c["clay"],(abs(y)<.65)*roar*(abs(y*4-np.rint(y*4))<.31)*light)
    # A pluck picks a fresh loaded bucket close to the working edge.
    if v["note"]==0.:
        v["chosen"] = round(swing-v["spin"])+(-1 if v["tooth"]%2 else 1)
    centre = arc(u-v["chosen"])
    full = abs(centre)<(.22+.17*v["pitch"])
    paint(rgb,i,c["edge"],full*hot*s.hero_light)
    rgb *= min(1.,.27+f.energy*3.6)
