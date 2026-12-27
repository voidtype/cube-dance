"""Cartagena walking home. A level gold bowl of three fruits rides above each
swinging, ruffled skirt. The voice plants pairs of guava lips on the front
posts. The first drop tosses the fruit in unison, splits it and catches it
on the skirts. On the return the two sides juggle across one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Beso (Fruta Fresca)", "artist": "Wakyin, Carlos Vives", "bpm": 124.0, "seconds": 197}
SWATCHES = {"papaya": "#ff6704", "melon": "#ff162a", "lime": "#b0ff0d",
            "gold": "#ffb907", "sea": "#104bff", "kiss": "#ff0084", "juice": "#ffdebc"}
KNOBS = {"Sway": Knob(1, .25, 1.55), "Basket": Knob(1, .64, 1.28)}
PADS = {"Beso": Pad("fire", "kiss"), "Toss": Pad("fire", "lime")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T
    # One unit along the rim is one side, zero is front centre.
    u = np.where(abs(x)<abs(z), np.where(z>0,x,4-x), np.where(x>0,2-z,6+z))*.5
    top, floor = [np.flatnonzero(~cube.posts & (y*sign>0) & (z>-.55)) for sign in (1,-1)]
    post = np.flatnonzero(cube.posts)
    x,y,z,u = [a.astype(np.float32) for a in (x,y,z,u)]
    return dict(score=Score(), voice=Hero("voice",340,1050), top=top, floor=floor,
                post=post, u=u, y=y, x=x, z=z, rim=(y<.895) | cube.diagonals,
                time=0., step=0., walk=0., hip=0., kick=9., clap=9., toss=99.,
                low=0., side=1, start=0, marks=[], pitch=.5, age=9., turn=1)


def paint(rgb,i,tone,power):
    j = np.flatnonzero(power>.006)
    if j.size:
        rgb[i[j]] += tone*power[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",340,1050), marks=[], age=9., kick=9., clap=9.,
                 toss=99., time=0., step=0., walk=0., start=0, low=0.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, step=0., walk=0., turn=1 if s.drops%2 else -1)
    n = e.beats-v["start"]
    mirror = n//8%2
    pair = n//16%2
    dance = (s.scene+s.drops)%4
    v["time"] += b
    v["toss"] = 0. if s.drop or f.pad["Toss"].pressed else v["toss"]+b
    age = v["toss"]
    fan = min(1.,max(0.,(10-age)*.5))
    go = max(s.drive,fan)
    if e.kick or s.drop:
        v["hip"] = 1 if v["hip"]<=0 else -1
        v["kick"] = 0.
        if not s.drop:
            v["step"] += v["turn"]*(.125 if dance in (0,2) else .25)*(-1 if mirror else 1)
    else:
        v["kick"] += b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["walk"] += (v["step"]-v["walk"])*(1-np.exp(-b/.26))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.18))
    low,t = v["low"],v["time"]
    k = np.exp(-v["kick"]/.42)
    sway = f.knob["Sway"]*(.085*np.sin(t*1.55)+.14*v["hip"]*k*go)
    cut = min(1.,max(0.,s.togo/8))
    alive = min(1.,.21+3*f.energy)
    fruit = [c["papaya"],c["lime"],c["melon"]]
    # The upper rods carry the fruit and the lower rods are the lip of the bowl.
    i = v["top"]
    u = v["u"][i]
    centre = v["walk"]+.04*np.sin(.45*t)
    d = u-.34*np.sin(centre*3.14)-.16*mirror+.08
    d -= 2*np.rint(d*.5)
    near = v["z"][i]>.65
    split = fan*(.5-.5*np.cos(np.pi*min(1.,age*1.85)))
    d = d / f.knob["Basket"]
    part = np.clip(np.floor(5*d+1.5).astype(int),0,2)
    separation = .18+.105*split
    lump = np.abs(d-(part-1)*separation)
    weight = np.where(near,1.,.24+.6*go).astype(np.float32)
    size = .079+.016*low+.02*fan
    light = weight*(.48+.36*go+.37*fan)
    rim = v["rim"][i] & (abs(d)<.29+.055*low)
    gold = rim*(light*(.62+.32*k)+min(.7,1.5*e.air)*max(0.,1-5*abs(f.audio.beat-.5)))
    coloured = np.array(fruit)[(part+pair+dance)%3]
    rgb[i] += coloured*((~rim)*(lump<size)*light)[:,None]
    juice = (lump<.03)*split*weight*.82
    # A clap pops a pair of pips out of each bowl. The hats catch the gold.
    pip = np.abs(abs(d)-.21-.42*v["clap"])<.055
    paint(rgb,i,c["juice"],juice+pip*weight*go)
    paint(rgb,i,c["gold"],gold)

    # The hem advances from hip to hip while three separate frills lift.
    i = v["floor"]
    u = v["u"][i]
    hem = u-sway-(.24 if mirror else -.24)*np.cos(t*.77)
    hem -= 2*np.rint(.5*hem)
    width = .15+.115*low+.09*k
    bright = np.where(v["z"][i]>.6,1.,.62*go)
    fabric = np.where((hem<0)[:,None], c["sea"], c["melon"])
    rgb[i] += fabric*((abs(hem)<width)*bright*(.16+.49*go+.34*k))[:,None]
    paint(rgb,i,c["gold"],(abs(abs(hem)-width)<.044)*bright*(.46+.45*go))
    # Trailing edge of the skirt peels back down the opposite side.
    tail = (v["x"][i]*np.sign(sway)<0) & (abs(v["z"][i]-.54+.48*k)<.21+.23*low)
    paint(rgb,i,c["sea"],tail*go*(.45+.46*k))
    i = v["post"]
    y = v["y"][i]
    side = np.sign(v["x"][i])
    front = v["z"][i]>0
    depth = np.where(front,1.,.49*go*((side>0)==bool(mirror))*(pair or fan))
    lift = .26*k+.23*low+sway*side*(1-2*pair)
    frill = (y+.70-lift*.7)/(.22+.075*low)
    for j,tone in enumerate(("melon","sea","gold")):
        cuff = np.abs(frill-j)<(.27 if j!=1 else .36)
        paint(rgb,i,c[tone],cuff*depth*(.23+.53*go+.22*k)*(1-.76*fan))
    if age<9:
        # A ballistic catch. The second time the left hand throws while the right catches.
        flight = (age/4+(side<0)*.5*(v["turn"]<0)+(~front)*.12)%1
        high = -.65+1.66*4*flight*(1-flight)
        for j,tone in enumerate(fruit):
            gap = abs(y-high+.29*j)
            paint(rgb,i,tone,(gap<.113)*fan*(.58+.49*front))
            paint(rgb,i,c["juice"],(gap<.033)*fan*.84)
    rgb *= alive*s.light*(.18+.82*cut)

    # A kiss has two lobes, a dark seam and a glint. A held vowel keeps its mark.
    v["age"] += b
    if h.note or f.pad["Beso"].pressed or (h.on and abs(h.pitch-v["pitch"])>.23 and v["age"]>.36):
        v["side"] *= -1
        v["marks"] = v["marks"][-1:]+[[v["side"],.035+.47*h.pitch,0.]]
        v.update(pitch=h.pitch, age=0.)
    for mark in v["marks"]:
        mark[2] += b
        old = mark[2]
        strength = max(np.exp(-old/.6),h.level*.78 if mark is v["marks"][-1] else 0.)
        if strength<.04:
            continue
        dy = y-mark[1]-.09*min(1.,old)
        lips = front & (side==mark[0]) & (abs(dy)>.025) & (abs(dy)<.15+.095*strength)
        at = i[lips]
        rgb[at] = rgb[at]*(1-strength)+c["kiss"]*strength*alive*s.hero_light
        rgb[i[lips & (abs(dy+.088)<.028)]] += c["juice"]*strength*s.hero_light*alive
