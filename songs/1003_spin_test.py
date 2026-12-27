"""A centrifuge seen through its round inspection window. The cream gondola swings
on a long blue arm, one jerk forward per synth note. Orange graduations smear as
the bass winds it up. The clap throws the balance weight through a half turn.
At the drop the motor cuts. The empty arm falls, the capsule drifts upside down
and its helmet lamp sweeps back across the black window looking for a way home."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Space Cadet", "artist":"Flume", "bpm":98.0, "seconds":132}
SWATCHES = {"hull":"#ffedba", "visor":"#00ceff", "motor":"#0647f6", "dial":"#ff6b06"}
KNOBS = {"rpm":Knob(1,.3,1.8), "beam":Knob(1,.38,1.85)}
PADS = {"eject":Pad("fire","hull"), "reverse":Pad("toggle","dial")}
TAU = np.pi*2


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Polar coordinates on the face. The corner lacing belongs to the
    # glass, the rods right behind it to the graduated scale.
    i = np.flatnonzero(z>.755)
    a = (np.arctan2(y[i],x[i])/TAU).astype(np.float32)
    j = np.flatnonzero(abs(z)<=.755)
    k = np.flatnonzero((z<-.755)&cube.posts)
    mark = np.abs(32*a-np.rint(32*a))
    return dict(score=Score(), hero=Hero("lead",275,760), face=i, angle=a,
                dial=(z[i]<.89), bars=~cube.diagonals[i], mark=mark,
                tubes=j, along=z[j], wing=np.sign(x[j]), level=np.sign(y[j]),
                back=k, up=y[k], sign=np.sign(x[k]),
                pos=.25, speed=.04, push=0., pitch=.5, tick=9., kick=9., snap=9.,
                drift=99., origin=0., lamp=0., balance=.5, side=1, bass=0., clock=0., start=0)


def wrap(a):
    return a-np.rint(a)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",275,760), pos=.25, speed=.04, push=0., pitch=.5,
                 tick=9., kick=9., snap=9., drift=99., balance=.5, side=1,
                 bass=0., clock=0., start=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["tick"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["tick"]>.21):
        v.update(pitch=h.pitch,tick=0.,push=v["push"]+.038+.035*h.pitch)
    if e.snap:
        v["side"] *= -1
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.14))
    if s.drop or f.pad["eject"].pressed:
        v.update(drift=0.,origin=v["pos"],lamp=v["pos"],start=e.beats,push=0.)
    else:
        v["drift"] += b
    d,t = v["drift"],v["clock"]
    loose = d<40
    n = e.beats-v["start"]
    left, pair, act = n//8%2,n//16%2,n//32%5
    kick,snap,low = v["kick"],v["snap"],v["bass"]
    thump,clap = np.exp(-kick/.32),np.exp(-snap/.35)
    flash = max(np.exp(-v["tick"]/.38),h.level*.84)
    burst = min(1.,max(0.,(11-d)/3))
    build = min(1.,max(0.,1-s.togo/18))
    go = max(s.drive,burst)
    way = -1 if f.pad["reverse"].active else 1
    # Run up in stages. With the drums out, the gondola rocks on its own weight.
    target = (.033+go*(.053+.033*act)+.086*low+.21*build)*f.knob["rpm"]
    v["speed"] += ((0. if loose else target)-v["speed"])*(1-np.exp(-b/(.38 if loose else 1.6)))
    lurch = v["push"]*(1-np.exp(-b/.095))
    v["push"] -= lurch
    v["pos"] = (v["pos"]+way*(v["speed"]*b+lurch*(not loose)))%1
    v["lamp"] += way*((.15+.058*pair)*b+lurch)
    v["balance"] += (.5+.16*v["side"]-v["balance"])*(1-np.exp(-b/.18))
    if loose:
        # At release the tether falls back to six o'clock. The capsule
        # keeps its momentum, rolls over, then floats along the ceiling.
        pole = v["pos"] + wrap(.75-v["pos"])*(1-np.exp(-d/.8)) + .07*np.sin(d*4)*np.exp(-d/3)
        float_at = .25+.145*np.sin(.48*d)+.038*np.sin(1.2*d)
        if d>=16:
            blend = min(1.,(d-16)/3)
            float_at += (.25+.32*np.sin(.35*d)-float_at)*blend
        ship = .25 + wrap(v["origin"]-.25)*np.exp(-d/.82) + (float_at-.25)*(1-np.exp(-d))
    else:
        pole = v["pos"]
        ship = pole + .028*way*low
    dim = s.light*(1-.81*build**2)
    power = dim*(.44+.46*go+.15*burst)
    # Long arm and counterweight. The kick squeezes the far end inwards.
    i,a = v["face"],v["angle"]
    delta = wrap((pole-a)*way)
    counter = abs(wrap(delta-v["balance"]+.12*thump))
    run = .145+.108*low+.05*thump
    arm = (delta>0)&(delta<run)&v["bars"]
    motor = arm*(1.-np.maximum(delta,0)/.51)*(.88+.25*low)
    motor += (counter<.051+.03*thump)*(.76+.37*thump)
    if loose:
        motor *= np.where((abs(delta)<.1)|(v["mark"]<.20),1.,.04)
    # Scale painted behind the capsule, with wider ticks on the working side.
    side = wrap(a-(.5 if left else 0.))
    if act in (1,3):
        side = wrap(a-.25-.5*pair)
    smear = v["mark"]<.092+.16*low+.10*build
    sector = abs(side)<.12+.26*low
    dial = v["dial"]*smear*sector*(.5+.46*go)
    needle = abs(wrap(a-v["side"]*(.05+.38*min(1.,snap*1.5))-.25))
    orange = dial + (needle<.026+.055*clap)*clap*1.27
    if pair:
        orange += (abs(delta+.25)<.058)*go*(.63+.37*low)*smear
    # Helmet, gap, ribbed service module. The blue visor opens on every note.
    q = wrap((a-ship)*way*(-1 if loose else 1))
    size = .043+.021*flash+.011*burst
    helmet = abs(q)<size
    window = abs(q-.014)<.010+.012*flash
    pack = (q< -size-.024)&(q> -size-.068)&v["bars"]
    ivory = helmet*(~window)*(.7+.39*flash)+pack*(.42+.28*thump)
    blue = np.zeros_like(q)
    if loose:
        # Detached searchlight passes behind the ship, never over its silhouette.
        beam = wrap((v["lamp"]-a)*way)
        width = (.09+.09*burst+.062*v["pitch"])*f.knob["beam"]
        fan = (beam>0)&(beam<width)
        blue += fan*(1.-beam/width)*(.88+.28*flash)
        orange *= .27
        orange += (abs(wrap(beam-.5))<.077)*smear
    empty = (q>size+.012)|(q< -size-.08)
    cold = (blue*empty + window*(.85+.49*flash))*s.hero_light
    hull = ivory*s.hero_light*(1-.53*build**2)
    for j in range(3):
        rgb[i,j] = ((motor*c["motor"][j]+orange*c["dial"][j])*empty*power +
                    hull*c["hull"][j] + cold*c["visor"][j])
    # Four exhaust pipes. A kick fires the lower pair, the backbeat
    # vents the upper pair. At launch all four trail ionised gas.
    i,z,wing,level = v["tubes"],v["along"],v["wing"],v["level"]
    age = np.where(level<0,kick,snap)
    dist = .76-z-2.32*age
    jet = (abs(dist)<.28+.115*low)*np.maximum(0.,1-age)*go
    coil = z*(1.25+.45*pair)+.42*t*level+.16*wing
    fuel = (abs(wrap(coil))<.069+.094*low)*(wing*level==(-1 if left else 1))
    trail = (abs(wrap(coil-.5))<.20)*burst
    for j in range(3):
        rgb[i,j] = (jet*c["dial"][j]+fuel*c["motor"][j]*.93+trail*c["visor"][j]*.70)*power
    i,y,sgn = v["back"],v["up"],v["sign"]
    weight = abs(y-sgn*.64*np.sin(TAU*pole))<.13+.12*low
    rgb[i] = (weight*(.43+.35*thump)*power)[:,None]*c["motor"]
    rgb *= min(1.,.14+3*f.energy)
