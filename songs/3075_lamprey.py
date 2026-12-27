"""Brootle. A lamprey on the glass. The sub rolls a crescent of blue teeth
round the sucker. Its rasp shoots out on the kick and a silver fish jerks
in the current on the snare. The mouth clamps to the glass at the drop,
then the inner teeth turn against the outer ones. Second bite, the two
halves scissor. Third bite, the whole thing corkscrews into the tank.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Brootle", "artist": "Mad Zach", "bpm": 170.0, "seconds": 242}
SWATCHES = {"gum": "#5a16ff", "tooth": "#00ffdb", "scale": "#a2fff9", "deep": "#1646b9"}
KNOBS = {"bite": Knob(1.,.55,1.5), "twist": Knob(1.,.12,2.)}
PADS = {"latch": Pad("fire","tooth"), "grind": Pad("hold","gum")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # A ring in the plane of the crowd. Unwrap each quadrant around its
    # corner so tooth spacing is constant even when it crosses a brace.
    face = np.flatnonzero(z>.745)
    i = face
    a,b = x[i],y[i]
    r = np.maximum(abs(a),abs(b))
    u,w = a/r,b/r
    around = np.where(w>=abs(u),1+u,np.where(u>=abs(w),3-w,np.where(-w>=abs(u),5-u,7+w)))/8
    throat = np.flatnonzero((abs(z)<=.745)&cube.rails)
    back = np.flatnonzero(z<-.745)
    runs = np.zeros(cube.n,np.float32)
    for part in cube.runs:
        runs[part] = cube.rng.random()
    return dict(x=x,y=y,z=z, face=face,throat=throat,back=back,arc=around,
                layer=(r>.9),lip=z[i]>.9, ridge=cube.diagonals[i], runs=runs,
                score=Score(),hero=Hero("bass",46,218), time=0., spin=0., turn=0.,
                low=0., snap=9.,kick=9., hook=1, bite=99., last=0, start=0,
                pitch=.42, ring=0., count=0, hit=9., lung=0.)


def colour(rgb,i,tone,mask):
    j = np.flatnonzero(mask>.01)
    if j.size:
        rgb[i[j]] += tone*mask[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",46,218),time=0.,spin=0.,turn=0.,low=0.,snap=9.,
                 kick=9.,hook=1,bite=99.,last=0,start=0,pitch=.42,
                 ring=0.,count=0,hit=9.,lung=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["bite"] += dt
    v["hit"] += dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    if e.snap:
        v["hook"] *= -1
    if s.drop:
        v.update(start=e.beats,count=s.drops,spin=0.,turn=0.,ring=0.)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["count"] = sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                             for j,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)+.2*s.span) or s.drops
    if s.drop or f.pad["latch"].pressed:
        v["bite"] = 0.
    n = e.beats-v["start"]
    reverse = (-1 if n//8%2 else 1)*(-1 if f.reverse else 1)
    row = n//16%2
    act = (s.scene+max(0,v["count"]-1))%3
    t,age = v["time"],v["bite"]
    lock = min(1.,max(0.,(11-age)/2))
    grind = f.pad["grind"].held
    run = max(s.drive,lock,.9*float(grind))
    ready = min(1.,max(0.,s.togo/8))
    if h.note or (h.on and v["hit"]>.32 and abs(h.pitch-v["pitch"])>.23):
        v.update(hit=0.,last=v["last"]+1,pitch=h.pitch)
        v["turn"] += reverse*(.055+.11*h.pitch)
    v["low"] += (max(h.level,e.rumble)-v["low"])*(1-np.exp(-dt/.105))
    low = v["low"]
    push = (v["turn"]-v["spin"])*(1-np.exp(-dt/.12))
    v["spin"] += push
    v["ring"] += (push+dt*reverse*(.014+run*(.026+.064*low+.13*grind)))*f.knob["twist"]
    v["lung"] += dt*(.43+1.27*low)*(.4+.6*run)
    phase = v["ring"]
    attack = np.exp(-v["hit"]/.43)
    # Turbulence in the throat. A fish ducks to the opposite pair of
    # rails with each snap. Its tail forks across the separate strips.
    i = v["throat"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    take = (x*y*v["hook"]>0)
    flick = .16*np.sin(7*t)*(v["runs"][i]-.5)
    fish = z-.71+min(1.,v["snap"]*1.28)*1.58+flick
    water = abs(z-.46*np.sin(v["lung"]+x+.74*y))
    colour(rgb,i,c["deep"], (water<.105+.12*low)*(.24+.6*run))
    colour(rgb,i,c["tooth"],(abs(fish)<.26)*take*(.46+.54*run))
    colour(rgb,i,c["scale"],(abs(fish+.14)<.1)*take*.93)
    colour(rgb,i,c["gum"],(abs(fish-.47)<.11)*take*(v["runs"][i]>.4)*.69)
    if lock:
        spiral = np.arctan2(y,x)/TAU if act==2 else np.sign(x*y)*.29
        current = z*1.36+age*.65+spiral
        colour(rgb,i,c["tooth"],(abs(current-np.rint(current))<.156)*lock*.86)
    # The far end of the tank only catches the recoil of the bite.
    i = v["back"]
    wave = v["x"][i]*.65+v["y"][i]-.72*np.sin(2.5*v["lung"])
    colour(rgb,i,c["gum"],(abs(wave)<.11)*(lock+.12*run)*.63)
    # Sucker. A dark opening breaks the spiral. It swivels with the sub,
    # snapping shut when the mouth hits the glass.
    i,u = v["face"],v["arc"]
    outer,lip = v["layer"],v["lip"]
    gap = u-phase-.25-.16*v["pitch"]
    lobe = np.cos(TAU*gap)
    if act==1:
        lobe = np.cos(2*TAU*gap)
    elif act==2:
        lobe = np.cos(TAU*(gap+.18*np.sin(2*TAU*u+v["lung"])))
    aperture = .19-.44*run-.22*low-1.55*lock
    jaw = np.clip((lobe-aperture)*4,0,1)
    # The kick draws a broad rasp around both cheeks from the lower lip.
    cheek = abs(u-.625)
    cheek = np.minimum(cheek,1-cheek)
    thrust = cheek-.64*v["kick"]
    rasp = np.clip(1.36-abs(thrust)*21,0,1)
    colour(rgb,i,c["gum"],rasp*(.37+.63*run))
    colour(rgb,i,c["scale"],rasp*(abs(thrust)<.018)*lip*.83)
    # Snare throws the fish across the lip of the mouth before it recedes.
    escape = abs(u-.125-.123*v["hook"]+.23*v["hook"]*v["snap"])
    colour(rgb,i,c["scale"],(escape<.057)*max(0.,1-v["snap"])*.95)
    rgb *= s.light*(.21+.79*ready)
    # Two rows seen through each other. At impact they mesh exactly.
    mesh = min(1.,age/2)
    pitch = v["pitch"]
    teeth = (12,8,14)[act]+2*row
    turn = phase
    if act==1:
        turn = abs(u-.5)*2-u+phase
    a = (u+turn)*teeth
    b = a+mesh*(.5-2*phase*teeth+(.4+low)*np.sin(TAU*u*2+v["lung"]))
    if act==2:
        b += .5*np.cos(3*TAU*u-v["lung"])
    tooth = np.where(outer,a,b)
    root = abs(tooth-np.rint(tooth))
    width = (.105+.051*low+.043*attack+.045*lock)*f.knob["bite"]
    edge = np.clip(1+(width-root)*22,0,1)
    power = (.56+.38*run+.19*lock)*(.24+.76*ready)
    # A fang for each bass attack. Its neighbours fold back to let it bite.
    slot = ((v["last"]*3+int(pitch*5))%8+.5)/8
    d = abs(u-slot)
    d = np.minimum(d,1-d)
    fang = (d<.035+.017*low)*max(attack,.74*h.level)
    envelope = jaw*power*s.hero_light*(1-.83*fang)
    colour(rgb,i,c["gum"],(root>.444)*~lip*envelope*.84)
    colour(rgb,i,c["tooth"],edge*envelope*outer)
    colour(rgb,i,c["gum"],edge*envelope*(~outer)*1.16)
    colour(rgb,i,c["scale"],(root<.058)*lip*envelope)
    if lock:
        colour(rgb,i,c["gum"],v["ridge"]*(root>.21)*lock*.89)
    colour(rgb,i,c["scale"],fang*1.34*s.hero_light)
    rgb *= min(1.,.2+3.4*f.energy)
