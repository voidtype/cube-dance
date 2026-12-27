"""Tinker, tailor. A blue stripe just below the lip of a china plate rocks
across the four posts. Each syllable nudges another damson stone onto its
near rim and switches on a portrait lamp above. The count sticks on beggar.
The strings tip the plate, the stones slide together, and the thief takes
them away in a moving hole. Later the plate pitches from hand to hand.
"""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Tinker Tailor Soldier Sailor Rich Man Poor Man Beggar Man Thief",
        "artist": "Radiohead", "bpm": 179.96, "seconds": 303}
SWATCHES = {"china": "#fff2cd", "willow": "#3158df", "damson": "#d00738",
            "tin": "#a6b4ad", "chalk": "#69b9ff", "tunic": "#e63929",
            "navy": "#3639b0", "gold": "#ffb943", "thief": "#94ffde"}
KNOBS = {"tilt": Knob(1., .35, 1.3), "stones": Knob(1., .55, 1.4)}
PADS = {"count": Pad("fire","damson"), "steal": Pad("fire","thief")}
LAMPS = ("tin","chalk","tunic","navy","gold","tin","chalk","thief")


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # A single unwrapped arc around the front edge of the saucer, with
    # room past both ends for the stones to roll around the corners.
    floor = np.flatnonzero((y<-.77) & ~cube.posts & (z>-.62))
    arc = np.where(abs(x)<z,x,np.sign(x)*(2-z))[floor]
    rack = np.flatnonzero((y>.77)&(z>.74))
    pos = (x[rack]+1)*4
    cell = np.clip(pos.astype(int),0,7)
    edge = np.abs(pos-cell-.5)
    stem = np.flatnonzero(cube.posts | (cube.corners & (y<0)))
    return dict(x=x[stem],y=y[stem],z=z[stem],stem=stem, front=z[stem]>0, rack=rack,
                cell=cell,edge=edge,arc=arc,floor=floor, glaze=cube.diagonals[stem],
                score=Score(fade=False), hero=Hero("voice",315,850),
                t=0., count=-1, since=9., new=9., k=9., sn=9., tilt=0., pitch=.4,
                level=0., fly=99., start=0, hand=1, turn=0, pile=0., flick=0.)


def add(rgb,i,tone,a):
    j = np.flatnonzero(a>.006)
    w, light = i[j], a[j].astype(np.float32)
    for ch in range(3):
        rgb[w,ch] += tone[ch]*light


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,850), count=-1, since=9., new=9., k=9.,
                 sn=9., tilt=0., level=0., fly=99., turn=0, pile=0., start=0, flick=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    t = v["t"]
    v["since"] += b
    v["new"] += b
    v["fly"] += b
    if s.drop or f.pad["steal"].pressed:
        v.update(fly=0.,start=e.beats,count=7,new=0.,since=0.,turn=v["turn"]+1)
        if s.drop and f.track and f.track.phrase:
            v["turn"] = sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        v["hand"] = 1 if v["turn"]%2 else -1
    age = v["fly"]
    n = e.beats-v["start"]
    swing, reply = (n//8)%2, (n//16)%2
    # Count only the separated syllables. Short connecting sounds still
    # strike the lamp and give the plate a little rotational impulse.
    if h.note or f.pad["count"].pressed:
        v["new"],v["pitch"] = 0.,h.pitch
        v["flick"] = (.08+.16*h.pitch)*(-1 if v["count"]%2 else 1)
        if (age>11 and v["since"]>(.96 if s.drive>.5 else 1.7)) or f.pad["count"].pressed:
            v["count"] = 0 if v["count"]>=6 else v["count"]+1
            v["since"] = 0.
    v["flick"] *= np.exp(-b/.68)
    v["k"] = 0. if e.kick else v["k"]+b
    v["sn"] = 0. if e.snap else v["sn"]+b
    v["level"] += (e.rumble-v["level"])*(1-np.exp(-b/.42))
    low = v["level"]
    k, sn = v["k"], v["sn"]
    tip = np.clip((12-age)/2,0,1)
    drive = max(s.drive,tip)
    strong = min(1., .36+2.4*f.energy)
    dim = .18+.82*min(1.,max(0.,s.togo/8))**1.45
    note = max(.74*h.level,np.exp(-v["new"]/.64))
    # The quiet later string passage lifts one side, then the opposite
    # side. The first spill holds still long enough to see the stones land.
    if age < 12:
        sign = v["hand"]
        if v["turn"]%3==2:
            sign *= np.cos(np.pi*max(0.,age-3)/4)
        elif v["turn"]%3==0:
            sign *= np.cos(np.pi*age/6)
        lean = sign*.82
    else:
        lean = (.11+.17*s.storm)*np.sin(t*(.22 if reply else .125)) + v["flick"]
        if s.drops and s.storm>.6:
            lean += .37*(2*swing-1)
    v["tilt"] += (lean*f.knob["tilt"]-v["tilt"])*(1-np.exp(-b/(.39 if tip else 1.08)))
    v["pile"] += (v["tilt"]-v["pile"])*(1-np.exp(-b/.77))
    i,x,y,z = v["stem"],v["x"],v["y"],v["z"]
    kick = np.exp(-k/.52)*np.cos(4*k)
    centre = .04 + .09*np.sin(.30*t) - .22*kick*drive + (.13+.18*low)*z*np.sin(.19*t)
    d = y - centre + x*v["tilt"]
    weight = np.where(v["front"],1.,.48)
    width = .135+.085*low+.18*tip
    rim = np.clip((width-abs(d))*28,0,1)
    line = np.clip((.065-abs(d+width+.105))*39,0,1)
    add(rgb,i,c["china"],rim*weight*(.42+.22*drive+.21*tip))
    add(rgb,i,c["willow"],line*weight*(.63+.22*drive))
    # A second reflection separates from the lower line with the bass.
    echo = abs(d+width+.29+.40*low)
    add(rgb,i,c["willow"],(echo<.072+.088*low)*weight*(.22+.6*low))
    # Paired ringing chips rising from the two sides on a snare.
    cut = abs(d+1.12-1.23*sn)
    add(rgb,i,c["chalk"],(cut<.165)*weight*max(0.,1-sn*.56)*(.33+.48*drive))
    if tip:
        add(rgb,i,c["thief"],v["glaze"]*(x*v["tilt"]>0)*tip*.76)

    # Upper row of eight lamps. Only the last survives a spill.
    i,cell,edge = v["rack"],v["cell"],v["edge"]
    hues = np.asarray([c[a] for a in LAMPS],np.float32)
    count = max(v["count"],0)
    lamp = (cell<=count)*(.30+.22*drive)*(1-tip)
    lamp += (cell==count)*(.35+.65*note)
    bulb = np.clip((.36-edge)*13,0,1)
    rgb[i] += hues[cell]*(lamp*bulb)[:,None]
    add(rgb,i,c["china"],(cell==count)*(edge<.17)*note*.68)
    # A kick strikes the underside. The run stops short of the thief.
    arc,i = v["arc"],v["floor"]
    along = arc
    wave = abs(abs(arc)-2.6*k)
    add(rgb,i,c["willow"],np.clip((.43-wave)*12,0,1)*(.29+.61*drive))
    # The first stone reaches the low point first. As the plate rocks
    # each rolls a little further than the one behind it.
    pitch = .283-.092*min(1.,abs(v["pile"]))
    mid = 1.18*v["pile"]
    coord = (along-mid)/pitch+3.5
    ix = np.rint(coord)
    r = abs(coord-ix)
    present = (ix>=0)&(ix<=count)
    lip = (abs(arc)<1.68+.44*tip)
    add(rgb,i,c["willow"], lip*(.23+.18*low+.17*tip)*(~present))
    add(rgb,i,c["china"], lip*(r>.46)*(~present)*.28)
    # Keep the black setting around each pit clear of reflections.
    rgb[i[present]] *= .16
    stone = present*np.clip((.34*f.knob["stones"]-r)*21,0,1)
    add(rgb,i,c["damson"],stone*(1.06+.32*tip))
    add(rgb,i,c["china"],stone*(ix==count)*(.43+.64*note))
    add(rgb,i,c["chalk"],stone*(r<.068)*(.31+.28*tip))
    if tip:
        hole = abs(arc-v["hand"]*(2.35-4.7*np.clip((age-2)/8,0,1)))
        rgb[i] *= np.clip((hole-.35)*14,0,1)[:,None]
        add(rgb,i,c["thief"],(abs(hole-.42)<.042)*tip)
    rgb *= strong*dim*(1+.22*tip)
