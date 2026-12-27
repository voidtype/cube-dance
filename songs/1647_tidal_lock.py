"""No One Else. Pluto and Charon turn together on the front, cream and
smoke, always showing each other their rose faces. A voice runs along one
pink thread between them. The other moons whip past in two inclined orbits.
In the break the two drift apart. At the drop the thread contracts to a
spark and throws a tidal ring back through the frame. On the next encounter
their dark sides eclipse the smaller moons and the orbit reverses.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "No One Else", "artist": "Alix Perez, Ivy Lab", "bpm": 172.06, "seconds": 254}
SWATCHES = {"cream": "#ffce92", "smoke": "#596fa9", "rose": "#ff1967",
            "blush": "#ffadbe", "orbit": "#5d49d0"}
KNOBS = {"gravity": Knob(1., .45, 1.6), "distance": Knob(1., .6, 1.24)}
PADS = {"embrace": Pad("fire","rose"), "retrograde": Pad("toggle","orbit")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    a = np.arctan2(y,x)*(2/np.pi)
    j = np.flatnonzero(z>.82)
    # One outside rod, extended across each corner.
    line = (z[j]>.97) & ((np.maximum(abs(x[j]),abs(y[j]))>.97) | cube.diagonals[j])
    return dict(score=Score(), hero=Hero("voice",305,805), j=j, angle=a[j],
                line=line, sky=np.flatnonzero(z<=.82), depth=(1-z)*.5, a=a,
                x=x, y=y, z=z, 
                phase=.4, time=0., close=99., note=9., pitch=.4, toward=1,
                kick=9., snap=9., tilt=0., start=0, turn=0, bass=0., push=0.)


def arc(x):
    return x-4*np.rint(x*.25)


def lay(rgb, i, tone, mask):
    on = np.flatnonzero(mask>.009)
    rgb[i[on]] += mask[on,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",305,805),time=0., close=99., note=9., kick=9.,
                 snap=9., start=0, turn=0, bass=0., push=0., tilt=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    dt,e = f.dt/s.span,s.ear
    if s.drop or f.pad["embrace"].pressed:
        v.update(start=e.beats,close=0.,turn=v["turn"]+1)
        if s.drop and f.track and f.track.phrase:
            v["turn"] = max(1,sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                                   for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.08))
        v["phase"] = (v["turn"]-1)%4
    age = v["close"] = v["close"]+dt
    n = e.beats-v["start"]
    swap = n//8%2
    twin = n//16%2
    eclipse = v["turn"]%2==0 and v["turn"]>0
    way = -1 if eclipse ^ f.pad["retrograde"].active else 1
    rush = max(0., min(1.,(10-age)*.5))
    go = max(rush,s.drive)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.32):
        v.update(note=0.,pitch=h.pitch,toward=-v["toward"],push=.11+.16*h.pitch)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.21))
    low = v["bass"]
    v["time"] += dt*(.29+.71*go)
    t = v["time"]
    kick, snap = v["kick"], v["snap"]
    move = v["push"]*(1-np.exp(-dt/.24))
    v["push"] -= move
    speed = .055+go*(.135+.085*low+.08*twin)+.16*rush
    v["phase"] = (v["phase"] + way*(speed*dt*f.knob["gravity"]+move))%4
    phase = v["phase"]
    v["tilt"] += ((.28 if swap else -.28)-v["tilt"])*(1-np.exp(-dt/1.6))
    # Tilted outer orbits. Kick launches the nearer moon from the floor,
    # snare slings the other back down across its path.
    i = v["sky"]
    z,x,y = v["z"][i],v["x"][i],v["y"][i]
    tilt = v["tilt"]
    orbit = np.sin(.91*t)*x+np.cos(.91*t)*y+tilt*z
    other = np.sin(.63*t)*z-np.cos(.63*t)*y+.32*x
    d = v["depth"][i]
    power = .18+.82*go
    moon = np.abs(orbit) < .062+.105*low
    lay(rgb,i,c["orbit"],moon*power*(.37+.39*low))
    lay(rgb,i,c["smoke"],(abs(other)<.078)*power*(.28+.28*e.air))
    if kick<1.12:
        wave = abs(d-1.07*kick-.06)
        lay(rgb,i,c["rose"],(wave<.095)*power*max(0.,1.-.62*kick))
    if snap<1.:
        streak = abs(y+tilt*x-1.17+2.65*snap)
        lay(rgb,i,c["blush"],(streak<.21)*power*(1.-snap)*.78)
    # The meeting makes a torus seen end-on. It rocks on a diagonal,
    # leaving two hot arcs of the rim behind the pair.
    if rush:
        a = arc(v["a"][i]-phase)
        plane = d-.53-.39*np.cos(1.57*age)+(.18 if eclipse else -.18)*x*y
        ring = ((abs(plane)<.15) & (abs(a)<1.44)) | ((z<-.8) & (abs(abs(a)-1)<.235))
        lay(rgb,i,c["rose"],ring*rush*.82)
        lay(rgb,i,c["cream"],(abs(plane)<.04)*ring*rush*.5)
    dim = .22+.78*min(1.,max(0.,s.togo/8))
    rgb *= dim*s.light*(1-.27*h.shine)

    # The two lit faces look inwards. The unlit backs cut out a piece
    # of the satellite belt. On close approach only a pink spark fits.
    j = v["j"]
    u = arc(v["angle"]-phase)
    pulse = np.exp(-v["note"]/.52)
    breathe = .13*np.sin(.49*t)+.09*low
    meet = max(0.,1.-max(0.,age-1.4)/3.8)
    if age<16 and eclipse:
        meet = max(meet,.75*max(0.,1-abs(age-8)/2))
    gap = min(.99,(.75+breathe+.09*(1-go))*f.knob["distance"])
    gap *= .72+.28*min(1.,max(0.,s.togo/8))
    gap = gap*(1-meet)+(.32+.055*low)*meet
    radius = .162+.042*low+.016*rush
    dist = abs(u)-gap
    size = np.where(u<0,1.13,.87)*radius
    lead = s.hero_light
    for sign, colour in ((-1,"cream"),(1,"smoke")):
        planet = (sign*u>=0) & (abs(dist)<size)
        glow = (.62+.24*go+.17*rush+.19*pulse*(sign==v["toward"]))
        lay(rgb,j,c[colour],planet*glow*lead)
        lay(rgb,j,c["rose"],planet*(dist<-.42*size)*(.55+.45*h.level)*lead)
    # The kick pulls a wide crescent away from each night side. A snare
    # splits it into narrow rose crescents on the opposite diagonal.
    shell = dist-size
    wake = (shell>.055) & (shell<.12+.145*low+.12*e.thump)
    lay(rgb,j,c["orbit"],wake*(.21+.6*go)*s.light*dim)
    if snap<.8:
        spill = abs(shell-.11-.86*snap)<.09
        lay(rgb,j,c["rose"],spill*go*(1-snap)*s.light*dim)
    link = (abs(u)<gap-.7*size) & v["line"]
    lay(rgb,j,c["rose"],link*(.66+.28*h.shine)*lead)
    spot = gap*v["toward"]*(2*min(1.,v["note"]/(.4+.42*v["pitch"]))-1)
    signal = (abs(u-spot)<.095+.054*h.level)*(abs(u)<gap+.05)
    lay(rgb,j,c["blush"],signal*max(pulse,.77*h.level)*lead*(1-.87*meet))
    lay(rgb,j,c["cream"],(abs(u)<.071)*meet*lead)
    rgb *= min(1.,.12+3.3*f.energy)
