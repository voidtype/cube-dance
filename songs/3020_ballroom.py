"""A blowdart at the embassy ball. Eve's syllables blow pink bubbles down a lacquer
tube while a plum tailcoat with gold shoes steps out of range. Only the silver lip
and the swaying chandelier stay up in a lull. The hook fires the dart, the coat goes
rigid and falls along the floor and champagne beads spill out on the backbeat.
The second shot comes from the other wing, the last brings down both chandeliers."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Let Me Blow Ya Mind", "artist": "Eve, Gwen Stefani", "bpm": 180.1, "seconds": 230}
SWATCHES = {"coat":"#9c15d8", "velvet":"#62004e", "gold":"#ffab32",
            "pearl":"#ffecb2", "tuft":"#ff0063", "silver":"#f3dafa"}
KNOBS = {"swagger":Knob(1,.2,1.7), "beads":Knob(1,.5,1.55)}
PADS = {"puff":Pad("fire","tuft"), "curtsy":Pad("hold","coat")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front,back,wing = [np.flatnonzero(m) for m in (z>.78,z<-.78,abs(z)<=.78)]
    cord = np.flatnonzero((abs(x)>.78)&(abs(z)>.78))
    # Unfold the proscenium from the top left, in edge lengths. The coat can
    # fall around a corner without changing its length.
    paths = []
    for side in (1,-1):
        u,v = x*side,y
        rim = np.where(abs(v)>abs(u), np.where(v>0,.5+.5*u,2.5-.5*u),
                       np.where(u>0,1.5-.5*v,3.5+.5*v))
        paths.append((rim[front],rim[back]))
    return dict(score=Score(), voice=Hero("voice",400,1000), paths=paths,
                face=front, back=back, wing=wing, cross=np.flatnonzero(cube.diagonals),
                cord=cord, far=z[cord]<0, below=(1-y[cord])*.5,
                x=x, y=y[wing], z=z[wing],
                t=0., shot=99., step=5., clink=5., sway=0., turns=0, breath=[],
                act=0, bass=0., start=0)


def bar(d,w):
    return np.clip((w-abs(d))*105+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",400,1000), shot=99., step=5., clink=5.,
                 turns=0, breath=[], act=0, bass=0., start=0)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    if s.drop:
        v.update(act=s.drops,start=e.beats)
        if f.track and getattr(f.track,"phrases",None):
            v["act"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                           for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1) or s.drops
    n = e.beats-v["start"]
    if e.kick:
        v["turns"] += 1
    v["step"] = 0. if e.kick else v["step"]+b
    v["clink"] = 0. if e.snap else v["clink"]+b
    v["shot"] = 0. if s.drop or f.pad["puff"].pressed else v["shot"]+b
    t,shot,k,snap = v["t"],v["shot"],v["step"],v["clink"]
    party = max(0.,min(1.,(11-shot)/3))
    go = max(s.drive,party)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.18))
    bass = v["bass"]
    v["sway"] += b*(.43+.36*go+.28*bass)
    side = int(v["act"]==2) ^ int((s.scene)%2 and s.togo>16 and shot>16)
    r,rear = v["paths"][side]
    front,back,wing = v["face"],v["back"],v["wing"]
    y,z = v["y"],v["z"]
    pressure = np.clip(1-s.togo/14,0,1)
    live = min(1.,.23+3*f.energy)
    light = s.light*(1-.74*pressure)
    weight = (.22+.78*go)*(1+.45*party)
    def add(col,mask,where=front):
        hot = np.flatnonzero(mask>.001)
        if hot.size:
            rgb[where[hot]] += c[col]*mask[hot,None]

    # Loose chandelier strands. A clap knocks the end crystal off each string.
    row = v["cord"]
    x = v["x"][row]*(1-2*side)
    sway = np.sin(v["sway"]+.6*x)
    length = .34+.28*bass+.12*np.sin(.4*t)+.15*party
    below = v["below"]
    cord = (x<0) | (v["far"] & (party>.1)) | (1.9<shot<6.8)
    if v["act"]>=3 and party:
        length += .38*min(1.,shot*.6)
    slot = below + .08*sway + .07*e.crack
    gap = abs(slot-.215*np.rint(slot/.215))
    beads = bar(gap,(.039+.017*bass)*f.knob["beads"])*cord*(below<length)
    add("gold",beads*(.43+.48*go)*np.where(v["far"],.56,1.),row)
    add("pearl",beads*(gap<.018)*(.35+.65*e.air),row)
    if snap<2.4:
        drop = below-(.11+.09*sway+.36*snap*snap)
        add("gold",bar(drop,.10)*cord*(.33+.68*go),row)
        add("pearl",bar(drop,.042)*cord*(.46+.6*go),row)
    # The chandelier's arms swing in depth. The bass draws out their counterweights.
    d = z-.38*np.sin(v["sway"]+.6*v["x"][wing]*(1-2*side))
    gold = bar(abs(d)-.35,.075+.08*bass)*(y>0)
    add("gold",gold*weight,wing)
    add("pearl",gold*e.crack,wing)
    train = abs(z+.62-1.35*min(1.,k*.83))
    add("coat",(y<0)*bar(train,.18+.14*bass)*weight,wing)
    add("tuft",(y<0)*bar(train,.08)*e.thump,wing)
    # Kick heel and answering toe on the parquet. The shoe's reflection
    # splits on the backbeat, then the whole floor catches the falling coat.
    foot = 2.19+.28*(v["turns"]%2)+.22*np.exp(-k*2)
    heel = bar(r-foot,.12+.1*e.thump)
    add("gold",heel*weight)
    add("pearl",bar(r-foot+.07,.042)*weight)
    fan = abs(r-2.5)-.38*min(1.,snap)
    add("velvet",bar(fan,.135)*weight)
    add("tuft",bar(fan,.083)*max(0.,1-snap*.65)*weight)
    add("coat",bar(abs(rear-2.5)-.34*bass,.119)*weight*.58*(n//16%2 or party),back)
    rgb *= light*(1-.23*h.shine)

    # A stiff tailcoat folds around the corner. It gets up with a little kick.
    tip = np.clip((shot-.66)/1.45,0,1)**2 * np.clip((7.4-shot)/2,0,1)
    if f.pad["curtsy"].held:
        tip = max(tip,.54)
    skip = (.21*np.exp(-k*2)+.092*np.sin(1.56*t+.4))*f.knob["swagger"]
    head = 1.13+skip*(1-party)+.86*tip+.15*(n//8%2)*(1-party)
    along = r-head
    suit = (bar(along-.30,.145+.055*bass)+bar(along-.64,.086))
    add("coat",suit*(.48+.42*go+.42*party)*light)
    add("tuft",bar(along-.20,.032)*light)
    add("gold",bar(along,.075)*(.52+.52*go)*light)
    add("silver",bar(along+.05,.024)*light)
    if party:
        add("coat",bar(rear-1.45-.82*tip,.36)*party*.84,back)
        add("tuft",(v["x"][v["cross"]]*(1-2*side)>0)*party*.93,v["cross"])

    # The silver mouth slides out. Every syllable makes its own expanding
    # pearl of breath. The puff sweeps those pearls out ahead of it.
    mouth = .31+.16*np.sin(.29*t)+.18*h.shine+.21*pressure
    if shot<2:
        mouth = .65-.19*min(1.,shot)
    tube = (r<mouth)*(shot>1.25)
    add("velvet",tube*(.66+.31*go)*s.hero_light)
    add("silver",bar(r-mouth,.038)*(shot>1.25)*s.hero_light)
    if h.note:
        v["breath"] = v["breath"][-3:]+[[0.,h.pitch]]
    for one in v["breath"]:
        one[0] += b
        a,p = one
        bubble = bar(r-mouth*a,.043+.035*p)*tube*max(0.,1-a*.7)
        add("tuft",bubble*1.32*s.hero_light)
        add("silver",bubble*.62*s.hero_light)
    v["breath"] = [one for one in v["breath"] if one[0]<1.]
    if shot<3.2:
        dart = .62+.78*shot
        lag = dart-r
        add("tuft",bar(lag-.15,.22)*1.25)
        add("silver",bar(lag,.046))
        add("tuft",bar(lag-.52,.075))
    rgb *= live
