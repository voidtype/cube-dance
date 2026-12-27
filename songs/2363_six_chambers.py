"""Six chambers frame the singer. Each kick clicks the cylinder forward one
place, a clap ejects the spent brass down the barrel and the little stutters
in the synth strike a fresh primer. The empty chambers have dark centres.
At the hook it spins loose, catches and fires in sequence. The second time
it spins backwards and catches in opposite pairs, then in alternating threes."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "My Love", "artist": "Justin Timberlake, T.I.", "bpm": 120.0, "seconds": 276}
SWATCHES = {"steel": "#4841ef", "blue": "#618fff", "brass": "#ffab12", "primer": "#fff6c5"}
KNOBS = {"bore": Knob(1., .65, 1.24), "inertia": Knob(1., .45, 1.7)}
PADS = {"spin": Pad("fire", "blue"), "load six": Pad("hold", "brass")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # One unit per chamber, including the angle subtended by the corner pieces.
    angle = np.arctan2(x,y)*np.float32(3/np.pi)
    face = np.flatnonzero(z>.755)
    back = np.flatnonzero((z<-.755) & ~cube.corners)
    rod = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    return dict(hero=Hero("lead",310,890), score=Score(), face=face, back=back,
                angle=angle, rod=rod, depth=(1-z[rod])*.5, corner=cube.corners,
                lane=(x[rod]>0).astype(int)+2*(y[rod]>0), diagonal=cube.diagonals,
                count=0, turn=0., target=0., spin=99., origin=0., throw=0., stop=0.,
                snap=9., kick=9., striker=0, fired=np.full(6,10.), head=0,
                low=0., pitch=.4, last=9., loaded=1, meter=0., clock=0.)


def add(rgb,i,col,a):
    j = np.flatnonzero(a>.01)
    rgb[i[j]] += col*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(count=0,turn=0.,target=0.,spin=99.,snap=9.,kick=9.,last=9.,low=0.,loaded=1,head=0)
        v["fired"][:]=10.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["count"] = 0 if s.drop else v["count"]+int(e.beat)
    n = v["count"]
    step = (n//8)%2
    double = (n//16)%2
    act = (s.scene+s.drops)%3
    way = -1 if (step+s.drops)%2==0 else 1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.115))
    low = v["low"]
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["last"] += b
    v["fired"] += b
    v["spin"] += b
    if s.drop or f.pad["spin"].pressed:
        v.update(spin=0., origin=v["turn"], throw=(1 if s.drops%2 else -1)*(9+3*(s.drops%2)),
                 stop=2.*f.knob["inertia"], loaded=6, head=0)
        v["fired"][:]=10.
    age = v["spin"]
    release = max(0.,min(1.,(11-age)/2))
    speed = max(s.drive,release)
    free = min(1.,age/v["stop"]) if v["stop"] else 1.
    if free<1:
        v["target"] = round(v["origin"])+v["throw"]+.25*(s.drops%4)
        v["turn"] = v["origin"]+(v["target"]-v["origin"])*(1-(1-free)**2)
    else:
        if e.kick and age>v["stop"]+3:
            v["target"] += way*(1+int(double and act==2)+(.24 if act==1 else -.19 if act==2 else 0.))
        v["turn"] += (v["target"]-v["turn"])*(1-np.exp(-b/(.11*f.knob["inertia"])))
    if e.snap:
        v["striker"] = (v["striker"]+1+double)%4
    if age>11:
        v["loaded"] = min(6,1+n%32//6+int(s.storm>.65)*2)
    if s.togo<16:
        v["loaded"] = min(6,6-int(max(0.,s.togo)/3))
    # Repeated notes are peaks as well as pitch changes in a held syllable.
    attack = h.note or (h.on and v["last"]>.21 and
                        (abs(h.pitch-v["pitch"])>.17 or h.level>v["meter"]+.19))
    v["meter"] += (h.level-v["meter"])*(1-np.exp(-b/.20))
    if attack:
        v["last"],v["pitch"] = 0.,h.pitch
        v["head"] = (v["head"]+(1 if h.pitch<.58 else -1))%6
        v["fired"][v["head"]] = 0.
    # Stop dead. Six compact strikes over three beats. Only the struck
    # chamber lights up, with its previous neighbour cooling beside it.
    after = age-v["stop"]
    if 0<=after<3:
        shot = int(after*2)
        if after-shot*.5 < b+1e-5:
            targets = np.arange(0,6,(6,3,2)[(s.drops-1)%3])
            v["fired"][(shot+targets)%6] = 0.
    brass = 6 if f.pad["load six"].held else v["loaded"]
    # The depth beams show the throw of the slide and the return spring.
    i,d = v["rod"],v["depth"]
    k,p = v["kick"],v["snap"]
    foot = v["lane"]<2
    recess = abs(d-(.13+1.36*min(k,.58)))
    returner = abs(d-(.89-.74*low))
    put = (recess<.16)*(k<.8)*(.41+.58*speed)
    add(rgb,i,c["blue"],put*(foot | double))
    add(rgb,i,c["steel"],(returner<.09+.09*low)*(.22+.62*speed)*(~foot | step))
    case = (abs(d-1.45*p)<.2)*((v["lane"]%2)==v["striker"]%2)
    add(rgb,i,c["brass"],case*(.44+.56*speed))
    if release:
        add(rgb,i,c["blue"],(abs(d-.5)<.17)*release*.76)
    # The recess at the far end counter-rotates on the bass.
    i = v["back"]
    q = v["angle"][i]+.5*v["turn"]+.36*low
    cut = abs(q-np.rint(q))
    add(rgb,i,c["steel"],(cut<.05+.055*low)*speed*(.32+.38*release))
    i = v["face"]
    # In a break the cylinder swings on its hinge in a slow arc.
    tilt = (.5+.5*np.sin(v["clock"]*.56))*(1-speed)
    q = v["angle"][i]-v["turn"]-tilt
    ids = np.rint(q).astype(int)%6
    r = abs(q-np.rint(q))
    radius = (.26+.06*low+.042*e.thump)*f.knob["bore"]
    blur = (1-free)
    shell = (abs(r-radius)<.062+.026*speed+.022*blur)
    hot = np.exp(-v["fired"]/.46)[ids]
    loaded = ((ids*5)%6<brass)
    rim = (.43+.37*speed+.24*release)
    # Empty blue holes, a thin brass lip on the loaded side, and a dark
    # interval between that lip and the floating pin in the middle.
    add(rgb,i,c["steel"],shell*rim)
    add(rgb,i,c["blue"],shell*(q-np.rint(q)>0)*(.34+.43*e.thump))
    lip = (abs(r-.55*radius)<.045+.012*release) & loaded
    add(rgb,i,c["brass"],lip*(.62+.34*release))
    # Offbeat metal glints where the six outer walls join.
    air = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,3.1*e.air)
    add(rgb,i,c["primer"],(r>.442)*air*.7*(~v["corner"][i] | v["diagonal"][i]))
    # A clap traverses one half of the visible disc.
    cut = abs((v["angle"][i]-v["striker"]*1.5-3.9*p+3)%6-3)
    add(rgb,i,c["blue"],(cut<.65)*(p<.78)*(.43+.52*speed))
    if release:
        add(rgb,i,c["brass"],(r<.066+.088*blur)*release*.95)
    rgb *= s.light*(.29+.71*min(1.,max(0.,s.togo/8)))*(1-.14*h.shine)
    held = (ids==v["head"])*h.level
    strike = np.maximum(hot,.81*held)
    add(rgb,i,c["primer"],(r<.124+.162*strike)*strike*s.hero_light*1.32)
    add(rgb,i,c["brass"],(r<.062)*loaded*(release<.1)*.5*s.hero_light)
    rgb *= min(1.,.16+3*f.energy)
