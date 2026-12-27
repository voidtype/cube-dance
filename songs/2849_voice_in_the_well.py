"""Who Did She Become. Rose calls down an old well. Syllables sink in pairs
along the walls. From each impact a sea-green stranger sings back. The water
surges over the lip on the first drop. Then the voices trade places, and at
the last drop they meet, mouth to mouth, with a pearl between them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Who Did She Become", "artist": "Royalston/Amy Kisnorbo", "bpm": 172.0, "seconds": 297}
SWATCHES = {"rose":"#ff2367", "depth":"#1322aa", "echo":"#00e9c4", "pearl":"#fff3ef"}
KNOBS = {"well depth": Knob(1., .58, 1.6), "tide": Knob(1., .45, 1.45)}
PADS = {"answer": Pad("fire","echo"), "duet": Pad("hold","rose")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    # The inside of the well starts at the top centre and bends twice.
    u = np.where(abs(x)<abs(z),abs(x),abs(z))
    post = cube.posts
    d = np.where(post,2-y,np.where(y>0,u,4-u))
    d[cube.corners] = np.where(y[cube.corners]>0,1.,3.)
    front = z>.96
    walls = np.flatnonzero(front & (~cube.corners | ~cube.diagonals))
    depth = np.flatnonzero(~front & (z>-.93) & cube.rails)
    floor = np.flatnonzero(cube.rails & (y<0) & (z>-.86))
    lip = np.flatnonzero(cube.rails & (y>0) & (z>-.86))
    well = np.flatnonzero((post & ((z>0) | (abs(x)>1.24))) | (front & cube.diagonals))
    return dict(hero=Hero("voice",310,1050),score=Score(),front=walls,d=d[walls],
                back=np.flatnonzero((z<-.96) & post), path=d, depth=depth, floor=floor, lip=lip,
                well=well, x=x, y=y, z=z, u=u, 
                frontweight=np.where(front,1.,.46).astype(np.float32),
                time=0., kick=9., snap=9., wave=0., bass=0., calls=[],
                start=0, water=0., drop=0)


def stroke(rgb,i,tone,level):
    j = np.flatnonzero(level>.015)
    if j.size:
        a = level[j].astype(np.float32)
        k = i[j]
        for col in range(3):
            rgb[k,col] += tone[col]*a


def render(f,rgb):
    v, c = f.state,f.colour
    if f.discontinuity:
        v.update(calls=[],kick=9.,snap=9.,start=0,water=0.,drop=0,hero=Hero("voice",310,1050))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["time"] += b
    if s.drop:
        v.update(start=e.beats,drop=s.drops,calls=[])
        if f.track and f.track.phrase and f.track.elapsed is not None:
            ph = f.track.phrases
            v["drop"] = max(s.drops,sum(p.kind=="chorus" and (i==0 or ph[i-1].kind!="chorus")
                                  for i,p in enumerate(ph) if p.time<=f.track.elapsed+.2*s.span))
    n = e.beats-v["start"]
    side = 1-2*(n//8%2)
    turn = n//16%2
    act = n//32%3
    surge = max(0., min(1.,(11-s.since)/3))
    power = max(s.drive, surge)
    flooded = s.since<16 or (s.storm>.53 and v["drop"]>0 and s.calm<5)
    v["water"] += (float(flooded)-v["water"])*(1-np.exp(-b/(.55 if flooded else 3)))
    swap = flooded and v["drop"]==2
    duet = (flooded and v["drop"]>=3) or f.pad["duet"].held
    voice, reply = (c["echo"],c["rose"]) if swap else (c["rose"],c["echo"])
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+b
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.20))
    bass, t, water = v["bass"],v["time"],v["water"]
    v["wave"] += b*(.6+1.35*bass)
    x,y,z,u = v["x"],v["y"],v["z"],v["u"]
    weight = v["frontweight"]
    # Sub rocks the water. A tilted meniscus sticks to the stone on the way down.
    i = v["well"]
    rock = .20*np.sin(v["wave"]+1.3*x[i]+.85*z[i])
    height = -.82 + (.50*bass+.20*power)*f.knob["tide"] + rock + .46*water
    if s.since < 4:
        height += (1.85 if not duet else 1.32)*np.sin(np.pi*s.since/4)
    wet = height-y[i]
    pool = np.clip(wet*9,0,1)*np.clip(1.03-1.4*wet,0,1)
    rim = np.clip(1.7-abs(wet)*11,0,1)
    stroke(rgb,i,c["depth"],pool*(.60+.35*power)*(.61+.39*weight[i]))
    stroke(rgb,i,reply,rim*(.46+.39*power)*weight[i])
    # A kick displaces water from the middle in two rings. The refill
    # runs in from the sides, carrying a reflection of the pink voice.
    i = v["floor"]
    k = v["kick"]
    r = u[i] if not turn else 1-u[i]
    r = r+.09*np.sin(8*x[i]+4*z[i]+t)
    ring = np.clip(1.32-abs(r-1.9*k+.08)*4.2,0,1)
    trough = np.clip(1.2-abs(r-1.9*k+.46)*7,0,1)
    reflection = np.cos(5.4*r+v["wave"]+z[i]*2.)
    stroke(rgb,i,c["depth"],(reflection>.35)*(.52+.37*bass))
    stroke(rgb,i,reply,ring*(.32+.41*power)*(.45+.55*weight[i]))
    stroke(rgb,i,voice,trough*(.32+.41*power)*weight[i])
    # The snare draws the rope sharply across the mouth, turning the pulley.
    i = v["lip"]
    a = v["snap"]
    along = np.where(z[i]>.96,x[i]*side,z[i])
    if act==1:
        along = 2*abs(along)-1
    head = -.87+1.86*min(1.,a*1.52)**.55
    rope = np.clip(1.3-abs(along-head)*3,0,1)*max(0.,1-a/1.21)
    stroke(rgb,i,voice,rope*(.44+.51*power)*weight[i])
    i = v["depth"]
    falls = np.sin(9*z[i]+x[i]+v["wave"]*2)
    stroke(rgb,i,reply,(falls>.56)*water*(.5+e.air*.42))
    # During the flood the inside becomes the outside. Foam spills down
    # the far wall in long scallops, climbing on the second chorus.
    i = v["back"]
    trail = v["path"][i]+.18*x[i]*side+(.7 if turn else 0.)
    spill = np.cos(trail*(4.6 if act==2 else 3.2) + (1 if swap else -1)*v["wave"]*1.6)
    stroke(rgb,i,reply,(spill>.47)*water*(.25+.18*power))
    if surge:
        i = v["front"]
        rush = v["d"] if not swap else 4-v["d"]
        if duet:
            rush = abs(rush-2)
        crest = np.abs(rush-(4.-s.since*1.62 if not duet else 2.-s.since))
        stroke(rgb,i,reply,np.clip(1.45-crest*1.4,0,1)*.9)
    build = min(1.,max(0.,s.togo/8))
    rgb *= s.light*(.24+.76*build)*(1+.34*surge)

    # A syllable keeps its own width and flight time. The return is quicker
    # and thinner. Preserve dark gaps even during a run of very short syllables.
    if h.note or s.drop or f.pad["answer"].pressed:
        v["calls"] = v["calls"][-2:]+[[1. if f.pad["answer"].pressed else 0., h.pitch, side]]
    i, d = v["front"],v["d"]
    down, up = np.zeros_like(d), np.zeros_like(d)
    for call in v["calls"]:
        age, pitch, lean = call
        call[0] += b*(.40+.14*power+.12*pitch)/f.knob["well depth"]
        if age>1.74:
            continue
        lean = x[i]*lean*(.08+.22*turn)*np.sin(np.pi*age)
        radius = .145+.115*pitch
        if age<1:
            reach = 4*age
            down = np.maximum(down,np.clip(1.45-abs(d-reach+lean)/radius,0,1))
            if duet:
                up = np.maximum(up,np.clip(1.45-abs(4-d-reach-lean)/radius,0,1))
        else:
            reach = (age-1)*5.4
            up = np.maximum(up,np.clip(1.38-abs(4-d-reach+lean)/(radius*.84),0,1))
    v["calls"] = [call for call in v["calls"] if call[0]<1.74]
    # A held vowel hangs at the lip between calls and leaves a coloured wake.
    mouth = abs(d-(.42+.24*np.sin(.95*t)+.20*h.pitch))
    down = np.maximum(down,np.clip(1.26-mouth*4.8,0,1)*(.49+.32*h.level))
    bright = s.hero_light*(.4+.6*build)
    stroke(rgb,i,voice,down*bright)
    stroke(rgb,i,reply,up*bright*.77)
    stroke(rgb,i,c["pearl"],(up*down)*bright*.37)
    rgb *= min(1.,.28+3*f.energy)
