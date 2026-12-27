"""Four pairs of hands stretch strudel dough in a blue kitchen. The chords
pull it out by inches. A voice leaves a fine ivory crease in the peach skin.
All four lift as one at the drop. The dome trembles overhead, sails down
over their wrists and rises again, the second time folding over itself."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "As One feat. Pat Fulgoni", "artist": "Keeno", "bpm": 175.0, "seconds": 285}
SWATCHES = {"linen": "#fff2c7", "peach": "#ff6a37", "lamp": "#ed1247",
            "night": "#2731b2", "flour": "#aabaff"}
KNOBS = {"stretch": Knob(1.,.5,1.42), "billow": Knob(1.,.62,1.32)}
PADS = {"toss": Pad("fire","peach"), "float": Pad("hold","linen")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Unfold the four side walls. Posts and lacing belong to the
    # front and back sheets, not twice to the side ones as well.
    side = np.where(cube.rails & (abs(z)<abs(x)),np.where(x>0,1,3),np.where(z>0,0,2))
    u = np.choose(side,[x,-z,-x,z]).astype(np.float32)
    outer = np.maximum(abs(x),abs(z))>.9
    top = (y>.76)&~cube.posts
    bottom = (y<-.76)&~cube.posts
    # Use only the outer chord behind the cooks, leaving dark space
    # inside the frame when the dough fills the ceiling.
    keep = (side==0) | ((side==2)&outer&(abs(z)>.9)) | ((side%2==1)&outer)
    # Rods at the same projected position share a sample. The last
    # sample stays black for unlit inner rods. Scatter once per frame.
    physical = np.flatnonzero(keep)
    key = np.stack((np.rint(u*90),np.rint(y*90),side,cube.posts,top,bottom),axis=1)
    _,first,lookup = np.unique(key[physical],axis=0,return_index=True,return_inverse=True)
    idx = physical[first]
    pixels = np.full(cube.n,len(idx),np.int32)
    pixels[physical] = lookup.ravel()
    buffer = np.zeros((len(idx)+1,3),np.float32)
    side = side[idx].astype(np.int32)
    u = u[idx]
    return dict(hero=Hero("voice",300,910), chords=Hero("stab",220,1030), score=Score(),
                u=u, d=abs(u), y=y[idx], side=side, post=cube.posts[idx], top=top[idx],
                bottom=bottom[idx], front=side==0, dust=cube.rng.random(len(idx)).astype(np.float32),
                depth=np.choose(side,[1.,.59,.39,.59]).astype(np.float32),
                pixels=pixels, rgb=buffer,
                phase=(side*.85).astype(np.float32), offset=(side*1.57).astype(np.float32),
                pull=np.zeros(4), grip=np.zeros(4), bunch=np.zeros(4), player=0,
                order=(0,3,1,2), t=0., breath=0., pitch=.5, age=99., drop=0,
                start=0, kick=9., snap=9., bass=0., note=9., air=0., sign=1.)


def render(f,out):
    v,c = f.state,f.colour
    rgb = v["rgb"][:-1]
    if f.discontinuity:
        v.update(hero=Hero("voice",300,910), chords=Hero("stab",220,1030),
                 player=0, kick=9., snap=9., age=99., start=0, drop=0, note=9., air=0., bass=0.)
        v["pull"].fill(0)
        v["grip"].fill(0)
        v["bunch"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    chord = v["chords"].hear(f.audio,e,f.dt,s.span)
    v["t"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["note"] += b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.27))
    low = v["bass"]
    if h.note:
        v.update(note=0., pitch=h.pitch, sign=-v["sign"])
    if s.drop:
        v.update(drop=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    if s.drop or f.pad["toss"].pressed:
        v["age"] = 0.
        v["pull"][:] = 1.
    else:
        v["age"] += b
    age = v["age"]
    n = e.beats-v["start"]
    act = (n//32+max(0,v["drop"]-1))%3
    second = v["drop"]>=2
    flight = min(1.,max(0.,(11-age)/3))
    go = max(s.drive,flight)
    v["air"] += (max(flight,s.storm if v["drop"] else 0.,float(f.pad["float"].held))-v["air"])*(1-np.exp(-b/1.8))
    air = max(flight,v["air"])
    t = v["t"]
    # A strong tug leaves a pucker which has to relax before the next
    # cook can take a turn. The four agree by the end of the build.
    pull = v["pull"]
    v["bunch"] *= np.exp(-b/1.18)
    if chord.note and v["bunch"].max()<.76:
        k = v["order"][v["player"]%4]
        v["player"] += 1
        pull[k] = min(1.,pull[k]+.16+.14*chord.level)
        v["bunch"][k] = 1.
    pull[:] *= np.exp(-b/(23+61*go))
    ready = np.clip((29-s.togo)/26,0,1)
    target = np.maximum(pull,.94*ready)
    v["grip"] += (target-v["grip"])*(1-np.exp(-b/.53))
    side,u,d,y = v["side"],v["u"],v["d"],v["y"]
    grip = v["grip"][side].astype(np.float32)
    tuck = v["bunch"][side].astype(np.float32)
    size = np.minimum(1.12,.25+.7*grip*f.knob["stretch"]+.24*low+.15*go)
    depth = v["depth"]
    voice = max(h.level,np.exp(-v["note"]/.57))
    v["breath"] += b*(.31+.83*h.level+.42*go)
    # A convex canopy. Its centre reaches the ceiling before the hem.
    # Let it hang there for three beats before gravity takes over.
    up = min(1.,age/(2.1 if second else 3.4))
    down = min(1.,max(0.,(age-5)/4))
    toss = (1-(1-up)**3)*(1-down**2)
    rhythm = np.sin(.7854*t+1.35*act)
    sway = (.46+.31*rhythm+.11*e.thump)*air
    high = max(float(f.pad["float"].held),toss*flight+(1-flight)*sway)
    wave = .093*np.sin(5*u+v["breath"]+v["phase"])*(.28+voice)
    twist = (.13+.19*second)*np.sin(.55*t+v["offset"])*u*air
    bow = (.25+.4*high+.17*low)*f.knob["billow"]
    base = -.96+.33*grip+.38*go+.19*low+.16*tuck
    level = base*(1-air)+air*(-.7+1.94*high)
    height = level+wave+twist+bow*(.46-d*d)
    dist = y-height
    width = .18+.12*go+.12*low+.06*voice
    sheet = np.clip((width-abs(dist))*10+.45,0,1)
    sheet *= np.clip((size+.25*air-d)*9+.8,0,1)
    # A second fold moves up under the first from the other side.
    fold = None
    if second and air>.17:
        fold = abs(y+.62*height+.22*np.cos(4*u-t))
        fold = np.clip((.14+.09*low-fold)*12,0,1)*air
    # The hem rests on the rails when not airborne. Small dark hand
    # silhouettes interrupt it and sapphire cuffs stay just underneath.
    palm = abs(d-(.12+.49*size+.1*tuck))
    hands = (palm<.092+.036*tuck) | ((palm>.132)&(palm<.18)&(d<.61))
    cloth = v["bottom"]&(d<size)&~hands
    rest = (1-.83*high)*(.52+.28*grip+.16*low)
    if air>.4 and high>.37:
        roof = v["top"]&(d<.26+.78*high)&~hands
        sheet = np.maximum(sheet,roof*air*(.6+.39*high))
    edge = np.clip(1-abs(dist+width)*13,0,1)*v["post"]
    fabric = np.maximum(sheet,cloth*rest)
    holes = hands & ~v["post"]
    fabric[holes] = 0.
    fabric *= depth
    thin = np.clip(.18+.47*grip+.24*high+.25*tuck,0,1)
    light = fabric*thin*.49
    for channel in range(3):
        rgb[:,channel] = c["peach"][channel]*fabric+c["lamp"][channel]*light
    if fold is not None:
        other = (fold>.12)&~holes&(sheet<.16)
        rgb[other] = c["lamp"]*(fold[other]*depth[other])[:,None]
    trim = np.flatnonzero(edge>0)
    rgb[trim] += c["linen"]*(edge[trim]*depth[trim]*(.35+.32*air))[:,None]
    # Bass lifts the two wrists from the floor. A kick flicks the cuffs
    # up to the sheet, each alternate eight beats one side goes first.
    delay = .29*(u>0 if n//8%2 else u<0)*(1-flight)
    wrist = -.84+low*.58+.22*tuck+.38*grip+.13*np.sin(t+u)
    punch = y+.94-1.73*(v["kick"]-delay)
    cuff = (abs(y-wrist)<.115+.094*low)&v["post"]
    launch = (abs(punch)<.19)&v["post"]&(v["kick"]<1.37)
    rgb[cuff] = c["night"]*(depth[cuff,None]*(.62+.5*go))
    rgb[launch] += c["flour"]*(depth[launch,None]*(.26+.47*go))
    # Flour snaps off both hands on a snare, out towards the corners.
    p = v["snap"]
    crumbs = (abs(d-.13-.84*p)<.25)&(v["top"] if high>.49 else v["bottom"])
    rgb[crumbs] += c["flour"]*((v["dust"][crumbs]>.39)*depth[crumbs]*(.3+.6*go))[:,None]
    rise = (abs(y-wrist-.87*p)<.15)&v["post"]&(v["dust"]>.52)
    rgb[rise] += c["linen"]*(depth[rise,None]*(.37+.53*go))
    # The kitchen lamp shines through the stretched dough at takeoff.
    if flight:
        catching = (y<height)&v["post"]&(y>height-.66)&v["front"]
        rgb[catching] += c["lamp"]*depth[catching,None]*flight*.64
        remnant = v["bottom"] & (d>.7*high) & ~hands & v["front"]
        rgb[remnant] += c["peach"]*flight*.53
        rgb[v["bottom"] & (d<.7*high)] = 0.
    rgb *= s.light*(1-.72*np.clip((9-s.togo)/7,0,1))
    # One bright crease follows each syllable across the nearest hem.
    pos = v["sign"]*(1.47*v["pitch"]-.7)+.19*np.sin(v["breath"])
    if act==2:
        pos *= -1
    seam = abs(u-pos) if not second else abs(d-abs(pos))
    bright = v["front"]&(seam<.115+.18*voice)&(v["top"] if high>.44 else v["bottom"])
    lip = v["front"]&v["post"]&(abs(dist-.11)<.065+.139*voice)
    rgb[bright | lip] = c["linen"]*(.58+.42*voice)*s.hero_light
    # Before the toss a faint reflection of the moving hands appears
    # in the ceiling lamp. Both reflections join when the sheet is raised.
    if air<.4 and n>=16:
        mirror = v["top"]&v["front"]&(palm<.114)&(d<.8)
        rgb[mirror] = c["peach"]*(.24+.46*voice)*s.light*(1-ready)
    rgb *= min(1.,.27+3*f.energy)
    np.take(v["rgb"],v["pixels"],axis=0,out=out,mode="clip")
