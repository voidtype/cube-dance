"""The little holdout house from I Refuse gets earthquake legs. Diggers on two
telescoping arms jab on the snare and bass buckles the turquoise high rises.
Each syllable fires a pair of coral shouts from the red roof. Its first stamp
tears up the pavement, pitching the house across the street on each aftershock.
Next time it sticks to the ceiling and the towers start falling up. Between
breaks the lamp stays lit and the machines sink into their foundations."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "I Refuse (Shock One Remix)", "artist": "Netsky", "bpm": 175.0, "seconds": 387}
SWATCHES = {"brick": "#ff5029", "roof": "#ff005a", "lamp": "#ffe6ce",
            "steel": "#00aeaf", "scoop": "#caff24"}
KNOBS = {"Recoil": Knob(1.,.3,1.45), "Storeys": Knob(1.,.4,1.5)}
PADS = {"Stamp": Pad("fire","brick"), "Ceiling": Pad("toggle","roof")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    i = np.flatnonzero(z>.745)
    # Short side of the street is one unit. The front corners lie on integers.
    lap = (np.arctan2(x[i],y[i])*(2/np.pi)+1.5).astype(np.float32)
    j = np.flatnonzero((z<=.745) & (~cube.corners))
    along = np.where(abs(x[j])<abs(z[j]),x[j],z[j])
    return dict(h=Hero("voice",300,980), score=Score(), i=i, lap=lap,
                cross=cube.diagonals[i], j=j, post=cube.posts[j], y=y[j],
                sign=np.sign(x[j]), depth=z[j], along=along,
                count=0, base=0, drop=0, home=0.,
                boom=99., ram=99., note=99., hits=0, low=0., floor=0., side=1,
                cries=[], recoil=99., stamp=0., reach=.8)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("voice",300,980), count=0, base=0, drop=0, home=0.,
                 boom=99., ram=99., note=99., hits=0, low=0.,
                 floor=0., side=1, cries=[], recoil=99., stamp=0., reach=.8)
    h = v["h"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(base=e.beats, drop=s.drops, hits=0)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                            for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["base"]
    second = v["drop"]>=2
    wide = min(1.,max(0.,(11-s.since)/2))
    work = max(wide,s.drive)
    act = (s.scene+2*second)%4
    pounding = s.storm>.58 and v["drop"]
    v["boom"] = 0. if e.kick or s.drop else v["boom"]+dt
    v["ram"] = 0. if e.snap else v["ram"]+dt
    if e.snap:
        v["side"] *= -1
    if e.kick:
        v["hits"] += 1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.13))
    low = v["low"]
    v["floor"] += dt*low*(.6+work)*(-1 if n//8%2 else 1)
    v["recoil"] += dt
    period = 4 if pounding and act in (1,3) else 8 if work>.55 else 16
    stamp = s.drop or (e.beat and n%period==0 and work>.3) or f.pad["Stamp"].pressed
    if stamp:
        v.update(recoil=0., stamp=v["home"], hits=0, count=v["count"]+1)
    jump = v["recoil"]
    # Shunt along the kerb, flip up the wall, then ricochet every four.
    if s.drop:
        v["count"] = 0
    corner = 0
    if pounding:
        corner = ((3,0), (0,1,0,3), (1,2), (1,0,3,2))[act]
        corner = corner[v["count"]%len(corner)]
    elif s.drops:
        corner = 3
    if f.pad["Ceiling"].active:
        corner = (1-corner)%4
    shift = (corner-v["home"]+2)%4-2
    v["home"] += shift*(1-np.exp(-dt/(.25 if pounding else .65)))
    v["note"] += dt
    if h.note:
        v["cries"] = v["cries"][-2:]+[[v["home"],0.,h.pitch]]
        v["note"] = 0.
    voice = max(h.level,np.exp(-v["note"]/.38))
    kick = np.exp(-v["boom"]/.46)
    ram = np.sin(np.pi*min(1.,v["ram"]/.86))**.7
    after = max(0.,1-jump/2.2)
    shake = f.knob["Recoil"]*after
    v["reach"] += (max(.42,1.12-.14*v["hits"])-v["reach"])*(1-np.exp(-dt/.16))
    dim = s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    i,u = v["i"],v["lap"]
    delta = (u-v["home"]+2)%4-2
    d = abs(delta)
    # The roof lifts free on the vocal. A black air gap separates it from the bricks.
    radius = .235+.042*work+.065*voice+.052*wide
    roof = radius+.052+.094*voice
    window = ((abs(d-.136)<.037) | v["cross"]) & (d<radius)
    home = d<radius
    cap = abs(d-roof)<.056
    # The two machines can only ram one wall at a time. Every kick
    # ratchets both arms in a tooth. A stamp throws both into reverse.
    active = (delta*v["side"]>0) | (wide>.5)
    mouth = np.maximum(roof+.14,v["reach"]+.52*shake-.42*ram*active)
    q = d-mouth
    tooth = (q>=0)&(q<.125+.068*ram)
    arm = (q>.205)&(q<.72+.30*wide)
    joints = ((q*4.4+.12*kick)%1 < .59)
    iron = arm*joints*(.12+.65*work+.23*wide)
    lime = tooth*(.13+work*(.51+.39*ram))
    # Twin pressure fronts from the old foundation after a jump.
    wave = abs(abs((u-v["stamp"]+2)%4-2)-jump*1.19)
    shock = (wave<.115+.21*wide)*after
    spit = np.zeros_like(u)
    for cry in v["cries"]:
        where,age,pitch = cry
        gap = abs((u-where+2)%4-2)-.38-age*(.86+.47*pitch)
        np.maximum(spit,(abs(gap)<.076+.046*pitch)*max(0.,1-age/1.42),out=spit)
        cry[1] += dt
    v["cries"] = [a for a in v["cries"] if a[1]<1.42]
    space = (d>roof+.07)*dim
    pink = cap*s.hero_light+spit*space
    orange = home*(~window)*(.84+.16*voice)*s.hero_light+shock*space
    glow = window*(.52+.68*voice)*s.hero_light+(wave<.047)*after*space
    for b in range(3):
        rgb[i,b] = (orange*c["brick"][b]+pink*c["roof"][b]+glow*c["lamp"][b]
                    +space*(iron*c["steel"][b]+lime*c["scoop"][b]))
    # Bass folds the distant floors like a concertina. The kick launches
    # a row of foundation blocks towards the house on both depth rails.
    j,y,x,z,p = v["j"],v["y"],v["sign"],v["depth"],v["post"]
    up = -y if (second ^ bool(n//16%2)) else y
    height = np.clip((.34+.63*low+.25*kick+.24*wide)*f.knob["Storeys"],.08,1.4)
    floors = (up*(2.65+low)+v["floor"]+.22*x)%1
    tower = p & (up+1<height*1.72) & (floors<.42)
    path = v["along"]*np.where(z<-.745,x,1.)
    debris = abs(path-.82+min(2.,v["boom"]*2.1))
    blocks = (~p) & (debris<.26) & (up<0) & (v["boom"]<.96)
    brace = (~p) & (up>0) & (abs(path-.59+.94*ram)<.10+.06*low)
    surge = (~p) & (abs(path-.72+1.5*((s.since*.62+.28*x)%1))<.29)
    for b in range(3):
        rgb[j,b] = dim*(work*(tower*(.35+.36*low)*c["steel"][b]+blocks*c["brick"][b]
                       +brace*(.34+.55*ram)*c["scoop"][b])+surge*wide*c["brick"][b])
    rgb *= min(1.,.23+3*f.energy)
