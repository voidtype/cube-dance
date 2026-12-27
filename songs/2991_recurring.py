"""One seventh written in red neon. Six unequal lengths of glass repeat
along both halves of the front, with a pale decimal point that jumps on the
lead. The bass multiplies the fraction and the lengths trade places. At
seven sevenths they stretch to six nines, escaping down the depth rails.
The next two drops divide them in counterpoint, then fold them back to front."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Infinity", "artist": "DC Breaks, Prolix", "bpm": 174.0, "seconds": 282}
SWATCHES = {"glass": "#ff0816", "ruby": "#970025", "arc": "#ff5137", "point": "#ffded7"}
KNOBS = {"spacing": Knob(1., .56, 1.2), "carry": Knob(1., .3, 1.8)}
PADS = {"nines": Pad("fire","arc"), "invert": Pad("toggle","glass")}
# Each multiple of 142857 is a rotation of the same sequence.
DIGITS = np.array([[int(a) for a in str(142857*k)] for k in range(1,8)], np.float32)


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T/1.3
    u = np.maximum(abs(x),abs(y))
    # Follow the four sides in edge units, splitting each into three slots.
    a,b = x/u,y/u
    path = np.where(b>=abs(a),1+a,np.where(a>=abs(b),3-b,np.where(-b>=abs(a),5-a,7+b)))*1.5
    side = (abs(z)<.79) & ~cube.posts & (abs(x)>.78) & ~cube.corners
    i = np.flatnonzero(~side)
    d = np.flatnonzero(side)
    return dict(score=Score(), lead=Hero("lead",475,1350), bass=Hero("bass",52,210),
                face=i, depth=d, z=z[d], pair=(x[d]*y[d]>0), lane=(x[d]>0),
                cell=path[i].astype(int)%12, centre=path[i]%1-.5, pos=path[i],
                focus=np.where(z[i]>0,1.,.32).astype(np.float32), front=z[i]>0,
                diagonal=cube.diagonals[i], foot=y[i]<-.79, roof=y[i]>.79,
                time=0., age=9., kick=9., clap=9., slam=99., tick=0, last=0,
                count=0, shift=0, note=0, since=9., pitch=.5, phase=0., low=0.,
                sizes=np.tile(DIGITS[0],2), index=np.arange(12), act=0)


def light(rgb,i,tone,m):
    j = np.flatnonzero(m>.01)
    rgb[i[j]] += m[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",475,1350),bass=Hero("bass",52,210),age=9.,kick=9.,
                 clap=9.,slam=99.,count=0,shift=0,since=9.,last=0,act=0,low=0.)
        v["sizes"][:] = np.tile(DIGITS[0],2)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    bass = v["bass"].hear(f.audio,e,f.dt,s.span)
    v["time"] += b
    v["age"] += b
    v["since"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["slam"] = 0. if s.drop or f.pad["nines"].pressed else v["slam"]+b
    v["low"] += (bass.level-v["low"])*(1-np.exp(-b/.12))
    if s.drop:
        v.update(last=e.beats, count=0, act=s.drops, phase=0.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["last"]
    flip = bool(n//8%2) ^ f.pad["invert"].active
    mirror = bool(n//16%2) ^ (v["act"]==2)
    mode = (n//32+v["act"])%4
    boom = v["slam"]
    flood = min(1.,max(0.,(12-boom)/3))
    go = max(s.drive,flood)
    low = v["low"]
    # A bass attack selects the next multiple. As the drums come in,
    # the lower six answer by division in the opposite direction.
    if bass.note or (e.kick and v["age"]>.52):
        v.update(count=(v["count"]+(-1 if flip else 1))%6, age=0.)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["since"]>.22):
        v.update(note=(v["note"]+1)%2, since=0., pitch=h.pitch)
        v["shift"] = (v["note"]*6+min(5,int(h.pitch*6))+3*mode)%12
    k,clap = v["kick"],v["clap"]
    t = v["time"]
    # The first drop holds the nines. The next cuts them from the
    # centre out, the last alternates long and short on opposing banks.
    j = v["index"]
    top = DIGITS[v["count"]]
    bot = DIGITS[(-v["count"] if mirror else v["count"])%6]
    lengths = np.concatenate((top,bot[::-1] if mirror else bot))
    if boom<8:
        release = 1.7+j%6*.78
        if v["act"]==2:
            release = 1+abs(j%6-2.5)*2
        elif v["act"]>=3:
            release = 1.25+(j%2)*3+j%6*.4
        lengths = np.where(boom<release,9.,lengths)
    v["sizes"] += (lengths-v["sizes"])*(1-np.exp(-b/(.06 if boom<.5 else .14)))
    i,cell = v["face"],v["cell"]
    # The end of each digit is closed by a cap of hot glass.
    width = (.064+.031*v["sizes"][cell])*f.knob["spacing"]
    push = np.exp(-k/.38)*go
    offset = (.45-width)*(.92 if flip else -.92)
    if mode in (1,3):
        offset *= np.where(cell%2==0,1.,-1.)
    if v["act"]>=3 and boom<8:
        offset *= np.cos(boom*np.pi)
    local = v["centre"]-offset*(1-1.85*push)
    gap = abs(local)
    bar = np.clip((width-gap)*32,0,1)
    focus = v["focus"]*np.where(v["front"],1.,.08+.17*go+.49*flood*(cell%2==flip))
    if s.calm>4 or (not s.drops and s.opened<24):
        focus *= np.where((cell<6)==flip,.095,1.)
    heat = (.38+.33*low+.36*flood+.19*push)*focus
    hot = np.clip((gap-width+.093)*24,0,1)
    light(rgb,i,c["glass"],bar*heat)
    light(rgb,i,c["arc"],bar*hot*focus*(.37+.5*go+.45*flood))
    # The kick underscores the lower bank, the snare crosses out a
    # pair of upper digits. Air lights only the cuts between numbers.
    heel = abs(v["pos"]-6)
    hit = (abs(heel-min(1.64,k*2.5))<.51)*v["foot"]
    light(rgb,i,c["arc"],hit*focus*go*max(0.,1-k))
    cut = abs(abs(v["pos"]-1.5)-1.7*min(1.,clap*1.7))
    light(rgb,i,c["point"],(cut<.4)*v["roof"]*focus*go*max(0.,.69-.94*clap))
    light(rgb,i,c["arc"],v["diagonal"]*focus*min(1.,e.air*2.3)*(.25+.65*go)*(flood+(1-flood)*(cell%3==v["count"]%3)))
    # Multiplication spills onto four depth rails. Each bass strike
    # advances a separate pair. The clap sends an answer the other way.
    i,z = v["depth"],v["z"]
    v["phase"] += b*(.12+.29*go+.27*low)
    u = z*(1.85 if mode%2 else 1.24)+v["phase"]*np.where(v["pair"],1.,-1.)
    echo = abs(u-np.rint(u))<(.075+.056*low)
    keep = np.where(v["pair"]==flip,1.,.08+.52*flood)
    light(rgb,i,c["ruby"],echo*keep*(.25+.73*go))
    a = np.where(v["pair"]==mirror,v["age"],clap)
    burst = np.clip((.28-abs(z-(.78-1.7*a)*np.where(v["lane"],1.,-1.)))*18,0,1)
    light(rgb,i,c["arc"],burst*(.08+.50*go+.23*flood))
    if flood:
        light(rgb,i,c["glass"],(abs(u-np.rint(u))>.39)*flood*.84)
    if not s.drops and s.opened<16:
        rgb[v["depth"]] *= .1
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*(1-.22*h.shine)

    # The decimal point punches through the glass, splitting in two
    # on the chorus. Leave an unlit space each side of the attack.
    i = v["face"]
    period = 6 if (flood or s.storm>.62) else 12
    delta = v["pos"]-(v["shift"]+.5)
    dist = abs(delta-period*np.rint(delta/period))
    power = max(.28,h.level,np.exp(-v["since"]/(.49*f.knob["carry"])))
    size = .16+.17*power+.07*flood
    rgb[i[(dist<size+.13)&v["front"]]] *= .08
    light(rgb,i,c["point"],(dist<size)*v["front"]*power*s.hero_light)
    rgb *= min(1.,.12+3.6*f.energy)
