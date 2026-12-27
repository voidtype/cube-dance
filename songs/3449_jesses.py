"""A falcon straining against two yellow straps. Each note lifts its hood to
reveal a lemon eye. Kick against glove, clap of barred wings. It breaks free
on a surge of bass, sweeps up over the crowd and banks along the ceiling.
On the next flight its shadow breaks loose and dives ahead of it."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Mat Zo - Illusion of Depth - 06 Fly While You're Still Free", "artist": "", "bpm": 124.0, "seconds": 316}
SWATCHES = {"wing":"#7822ff", "shade":"#3020c5", "jess":"#ffcf00", "eye":"#fff9ad"}
KNOBS = {"wingspan":Knob(1.,.58,1.4), "bank":Knob(1.,0.,1.7)}
PADS = {"release":Pad("fire","jess"), "stoop":Pad("hold","wing")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Distance up from the glove, measured along each half of the front.
    r = np.maximum(abs(x),abs(y))+.0001
    u = np.where(abs(x)>abs(y),1+.5*y/r,np.where(y>0,2-.5*abs(x)/r,.5*abs(x)/r))
    return dict(hero=Hero("lead",280,1280), score=Score(), x=x,y=y,z=z,
                face=np.flatnonzero(z>.81), u=u, outer=(abs(z)>.96),
                bars=np.flatnonzero(cube.posts), rails=np.flatnonzero(cube.rails),
                along=np.where(abs(x)<abs(z), x, z), laces=np.flatnonzero(cube.diagonals),
                beat=0., wing=0., kick=9., clap=9., note=9., pitch=.5, side=1,
                age=99., flight=0, slow=0., fast=0., peak=.001, low=0., take=0)


def paint(rgb,i,w,c):
    j = np.flatnonzero(w>.008)
    rgb[i[j]] += w[j,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",280,1280),beat=0.,wing=0.,kick=9.,clap=9.,note=9.,
                 age=99.,flight=0,slow=0.,fast=0.,peak=.001,low=0.,take=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["beat"] += b
    v["age"] += b
    t = v["beat"]
    # Listen for the step up out of the soft passages, even without a deck.
    wave = f.audio.wave
    level = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else f.energy
    for name, span in (("fast",.72),("slow",9.)):
        v[name] += (level-v[name])*(1-np.exp(-b/span))
    v["peak"] = max(v["fast"],v["peak"]*np.exp(-b/180))
    strong = v["fast"]/(.001+v["peak"])
    baseline = v["slow"]/max(.01,1-np.exp(-t/9.))
    lift = t>8 and v["age"]>21 and v["fast"]>1.31*baseline and strong>.59 and e.rumble>.18
    if (s.drop and v["age"]>15) or lift or f.pad["release"].pressed:
        v.update(age=0.,flight=v["flight"]+1,take=e.beats,wing=0.)
    age = v["age"]
    soar = min(1.,max(0.,(13-age)/4))
    weight = min(1.,max(0.,(strong-.32)*1.56))
    go = max(soar,s.drive*(.35+.65*weight))
    n = e.beats-v["take"]
    mirror, alternating, act = n//8%2, n//16%2, n//32%3
    away = age<12 or (v["flight"] and weight>.43 and s.drive>.45)
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    k, clap = v["kick"],v["clap"]
    v["note"] += b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.19 and v["note"]>.27):
        v.update(note=0.,pitch=h.pitch,side=-v["side"])
    call = max(h.level,.96*np.exp(-v["note"]/.43))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    low = v["low"]
    v["wing"] += b*(.47+.87*go+e.thump*.32)
    phase = v["wing"]
    dive = f.pad["stoop"].held
    if dive:
        height = .51
    elif away:
        height = 1.24+.33*np.sin(phase*.51)
        if age<3:
            height = .29+1.48*(1-(1-age/3)**3)
        elif act==2:
            height = 1.04+.68*np.cos(phase*.64)
    else:
        height = .47+.29*low+.13*np.sin(.53*t)
    bank = f.knob["bank"]*(.47 if away else .135)*np.sin(phase*.74)
    beat = .24*np.sin(phase)-.30*np.exp(-clap/.29)+.20*np.exp(-k/.25)
    # Slotted primaries on the posts. Each wing trails the wrist by a
    # different amount in a turn. Snare folds them against the body.
    i = v["bars"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    tip = height+bank*x+beat*(np.sign(x) if alternating else 1.)
    pos = 1+y*.5
    if v["flight"]%2==0 and away:
        pos = np.where(z<0,2-pos,pos)
    length = (.32+.26*go+.19*low+.18*soar)*f.knob["wingspan"]
    d = tip-pos+.17*(z<0)
    cuts = (d*6.2-.22*x-.26*v["outer"][i])%1.
    shape = (d>-.09)&(d<length)&(cuts<.54+.14*e.crack)
    paint(rgb,i,shape*np.where(z>0,.94,.34)*(.54+.46*go),c["wing"])
    paint(rgb,i,(abs(d)<.077)*(.35+.58*go)*(z>0),c["jess"])
    paint(rgb,i,((abs(y+1-2.6*clap)<.32)&(z>0))*(clap<.86)*go,c["wing"])

    # The glove dents at the heel, displacing the two knots out along the rail.
    i = v["rails"]
    u = v["along"][i]
    z,y = v["z"][i],v["y"][i]
    front = np.where(z>.72,1.,.36)
    heel = abs(u)-.62*(1-np.exp(-k*3.8))
    paint(rgb,i,(abs(heel)<.26)*(y<0)*(z>-.36)*front*max(0.,1-k)*go,c["jess"])
    field = (u+.31*np.sin(t*.63))*(2.1 if act==1 else 1.46)
    ground = (abs(field-np.rint(field))<.084+.11*low)&(y<0)&(z>-.64)
    paint(rgb,i,ground*front*(.34+.48*low),c["shade"])
    # Air slips in broken streaks over the two wings on the offbeat.
    hat = e.air*max(0.,1-4*abs(f.audio.beat-.5))
    wind = (u*(3+mirror)-.42*t)%1.
    paint(rgb,i,(wind<.245)*(y>0)*(z>-.55)*(.19*go+.7*hat+.43*soar),c["wing"])
    j = v["laces"]
    paint(rgb,j,((v["y"][j]>0)==bool(away))*(v["z"][j]>0)*(.31+.6*low),c["wing"])

    # The straps uncoil up both sides and stream behind the bird in flight.
    i = v["face"]
    u,x = v["u"][i],np.sign(v["x"][i])
    wrist = height+bank*x+.09*np.sin(phase+x)
    drag = wrist-u
    edge = v["outer"][i] == (x>0 if mirror else x<0)
    strap = edge & (drag>0)&(drag<(.76+.22*low if away else .9)) & (u>.09)
    paint(rgb,i,strap*(.51+.39*go),c["jess"])
    if away:
        wake = ((drag*4+.32*x)%1<.54)&(drag>0)&(drag<1.21)
        paint(rgb,i,wake*(.33+.39*soar),c["wing"])
    # The hood and the eye stay on the front, even in the dive.
    at = min(1.91,max(.19,height+.38*(v["pitch"]-.45)))
    eye = abs(u-at)
    chosen = (x==v["side"]) | (soar>.1)
    j = np.flatnonzero((eye<.24)&chosen)
    rgb[i[j]] *= .08
    paint(rgb,i,chosen*(eye<.19)*(eye>=.045+.09*call)*(.62+.38*call),c["wing"])
    paint(rgb,i,chosen*(eye<.045+.09*call)*(.39+.64*call),c["eye"])
    rgb *= (.37+.63*min(1.,f.energy*3.5))*(.42+.39*weight+.39*soar)*s.light
