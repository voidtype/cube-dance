"""Someone writing a name on Dark Beach. Syllables move a fingertip over the
front U, leaving strokes of blue fire. A kick throws grit sideways, the bass
pulls a violet undertow up through the writing and a clap breaks its crest.
On the drop the entire signature flies up into the sky. Later it peels apart
into two mirror signatures. At low water only the finger and its echo remain.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Dark Beach", "artist":"Pastel Ghost", "bpm":130.0, "seconds":221}
SWATCHES = {"ink":"#5211ee", "deep":"#2012bd", "spark":"#06bde9", "nail":"#cdfff9", "ghost":"#772cff"}
KNOBS = {"Memory":Knob(1,.35,2), "Tide":Knob(1,.35,1.45)}
PADS = {"Lift":Pad("fire","ghost"), "Twin":Pad("toggle","spark")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # One unit per side. Zero is the middle of the beach, +/-2 the sky.
    up = np.where(abs(y)>abs(x), np.where(y<0, abs(x)*.5, 2-abs(x)*.5), 1+y*.5)
    u = np.sign(x)*up
    face = np.flatnonzero(z>.74)
    floor = np.flatnonzero((y<-.78) & (z<.74))
    water = np.flatnonzero(cube.posts | (g.corner & (y<0)))
    sky = np.flatnonzero((y>.78) & (z<.74))
    return dict(hero=Hero("voice",285,790), score=Score(), face=face, u=u[face],
                order=np.argsort(u[face]), ordered=np.sort(u[face]),
                grain=g.grain, lane=g.lane.astype(np.float32), floor=floor,
                sand=np.where(abs(z[floor])<abs(x[floor]), 1-z[floor], 3-abs(x[floor])),
                sky=sky, water=water, x=x,y=y,z=z, time=0., kick=9., clap=9., age=9.,
                pen=-.36, target=-.24, old=.5, writing=np.zeros(len(face),np.float32),
                saved=np.zeros(len(face),np.float32), fly=99., hand=0, low=0., start=0)


def paint(rgb,i,tone,light):
    j = np.flatnonzero(light>.025)
    if j.size:
        ix,w = i[j],light[j].astype(np.float32)
        for k in range(3):
            rgb[ix,k] += w*tone[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9.,clap=9.,age=9.,fly=99.,start=0,hero=Hero("voice",285,790))
        v["writing"].fill(0)
        v["saved"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    t = v["time"]
    if s.drop or f.pad["Lift"].pressed:
        v["fly"],v["start"] = 0.,e.beats
        v["saved"][:] = v["writing"]
        v["writing"].fill(0)
    flight = v["fly"]
    v["fly"] += dt
    fan = min(1.,max(0.,(10-flight)/2))
    go = max(s.drive,fan)
    n = e.beats-v["start"]
    pair = (s.drops>0 and s.drops%2==0) or f.pad["Twin"].active
    turn = 1-2*(n//8%2)
    act = (s.scene+s.drops)%3
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.16))
    low,k,a = v["low"],v["kick"],v["clap"]
    # A wave slants across all four uprights. A clap tears its lip loose.
    i = v["water"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    tide = .28*np.sin(t*np.pi/4 + x*turn + z*.8)
    if act==2:
        tide += .23*np.sin(t*np.pi/2-z*2)
    crest = -.66 + (.24+.76*low+tide)*f.knob["Tide"] + .43*fan
    d = crest - y + .085*np.sin(v["lane"][i]*13+t)
    front = np.where(z>0,1.,.48)
    wet = (d>0)*(d<.16+.39*low+.11*fan)
    paint(rgb,i,c["ink"],wet*front*(.27+.65*go))
    paint(rgb,i,c["spark"],(abs(d)<.065+.05*low)*front*(.38+.42*go))
    if a<1.25:
        gap = abs(d+.98*a)
        spray = (gap<.16)*(v["grain"][i]>.25*a)
        paint(rgb,i,c["ghost"],spray*front*(1-.72*a)*(.24+.76*go))
    # Wet sand. The throw runs to the back and returns in reverse every four bars.
    i = v["floor"]
    q = v["sand"]
    if n//16%2:
        q = 3-q
    wet = np.sin(q*5.4-2.1*t+v["x"][i]*2)
    paint(rgb,i,c["deep"],(wet>.62)*(.24+.5*low)*(.46+.54*go))
    if k<1.4:
        lag = .55+2.55*k-q
        grit = (lag>0)*(lag<.78)*(v["grain"][i]>.23*lag)
        paint(rgb,i,c["spark"],grit*(1-.7*lag)*(.22+.61*go))
    # The hats pick out isolated stars. The whole sky catches the flying name.
    i = v["sky"]
    q = v["z"][i]+.64*v["x"][i]
    star = v["grain"][i] > .98-.09*e.air
    paint(rgb,i,c["nail"],star*(.15+.52*e.air)*(.58+.42*np.cos(t*3+q*13)))
    if fan:
        paint(rgb,i,c["ghost"],(np.sin(q*6+turn*flight*3)>.33)*fan*.67)
    i,u = v["face"],v["u"]
    if k<1.1:
        splash = abs(abs(u)-(.08+1.12*k))
        paint(rgb,i,c["ghost"],(splash<.16)*(.32+.66*go)*(1-.55*k))
    rgb *= s.light*(.2+.8*min(1,max(0,s.togo/8)))*(1-.27*h.shine)
    # Each new syllable draws a stroke. The contour sets its length and
    # changes of register can also start a stroke inside a held vowel.
    v["age"] += dt
    if h.note or (h.on and abs(h.pitch-v["old"])>.20 and v["age"]>.31):
        v["age"],v["old"] = 0.,h.pitch
        v["hand"] += 1
        side = turn*(1 if v["hand"]%2 else -1)
        v["target"] = side*(.12+1.02*h.pitch+.23*(n//16%2))
    if v["age"]>1.6:
        v["target"] = .57*np.sin(.72*t)
    last = v["pen"]
    v["pen"] += (v["target"]-last)*(1-np.exp(-dt/.152))
    pen = v["pen"]
    mark = v["writing"]
    mark *= np.exp(-dt/(1.15*f.knob["Memory"]))
    stroke = abs(u-(pen+last)*.5)<.066+abs(last-pen)*.5+.039*h.level
    np.maximum(mark,stroke*(.63+.37*h.level),out=mark)
    dust = .06+.83*(v["grain"][i]>.38+.31*np.sin(19*u+t))
    paint(rgb,i,c["spark"],mark*dust*.82*s.hero_light)
    if flight<12:
        # The inverted copy travels along both posts, then hangs overhead.
        reach = min(1.,flight/2)
        trail = abs(u)-1.98*(1-(1-reach)**2)
        source = trail if pair else trail*np.sign(u)
        reflected = np.interp(source,v["ordered"],v["saved"][v["order"]],left=0.,right=0.)
        curl = np.cos(trail*11+turn*flight*2)
        shade = np.maximum(reflected, (.42+.45*curl)*(abs(trail)<.70))
        paint(rgb,i,c["ghost"],shade*(curl>-.65)*min(1.,(12-flight)/3)*1.13*s.hero_light)
        paint(rgb,i,c["nail"],(abs(trail)<.12)*fan*.85)
    hot = max(h.level,np.exp(-v["age"]/.38))
    for pos,power in ((pen,1.),(-pen if pair else (2-abs(pen))*turn,.86 if pair else .48)):
        d = abs(u-pos)
        paint(rgb,i,c["spark"],(d<.11+.06*hot)*power*.78*s.hero_light)
        paint(rgb,i,c["nail"],(d<.042+.034*hot)*power*(.6+.46*hot)*s.hero_light)
    rgb *= min(1.,.18+3*f.energy)
