"""Opiuo's rubber version of the Diffused bench. Two sea-green slits focus on the lead.
A kick compresses the bellows, a snare shoots an image off each slit and the growl
warps the grating. The build sucks all the copies back onto the glass. Drops unpack
them in a concertina, swivel the lens, cross the beams and finally fold the print."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Opiuo Remix", "artist": "The Upbeats/Opiuo", "bpm": 175.0, "seconds": 357}
SWATCHES = {"lens": "#00efa1", "glass": "#008478", "copy": "#ff087c", "pin": "#d9ffdf"}
KNOBS = {"flex": Knob(1., .1, 1.6), "aperture": Knob(1., .6, 1.45)}
PADS = {"pluck": Pad("fire", "copy"), "prism": Pad("toggle", "lens")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    depth = cube.rails & (abs(x) > abs(z))
    i = np.flatnonzero(~depth)
    j = np.flatnonzero(depth)
    # Each half of a projected image continues round both corners to the rail midpoints.
    def image(a, b):
        u, v = a[i], b[i]
        return np.where(abs(u) > abs(v), v, np.sign(v)*(2-abs(u))), np.sign(u)
    return dict(score=Score(), hero=Hero("lead", 350, 790), screen=i, bench=j,
                axes=[image(x,y), image(y,x)], rear=z[i]<0, d=z[j], pair=np.sign(x[j]*y[j]),
                clock=0., start=0, plate=0, n=0, pitch=.5, centre=0., target=0., phase=0.,
                pluck=9., kick=9., clap=9., note=9., bass=0.)


def bar(d, w):
    return np.clip(.5+35*(w-abs(d)), 0, 1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",350,790), clock=0., start=0, plate=0, n=0, pitch=.5,
                 centre=0., target=0., phase=0., pluck=9., kick=9., clap=9., note=9., bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, plate=s.drops, phase=0., centre=0., target=0.)
        if f.track and f.track.phrase:
            v["plate"] = max(1,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                              for k,p in enumerate(f.track.phrases)
                              if p.time <= (f.track.elapsed or 0)+.3*s.span))
    n = e.beats-v["start"]
    sign = 1-2*(n//8%2)
    act = (max(0,v["plate"]-1)+s.scene)%4
    bloom = min(1.,max(0.,(12-s.since)/4))
    go = max(bloom,s.drive)
    early = not s.drops and s.opened < 40
    wide = max(0.,min(1.,s.togo/10))
    v["clock"] += b
    t = v["clock"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap or s.drop else v["clap"]+b
    v["pluck"] = 0. if f.pad["pluck"].pressed or s.drop else v["pluck"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.12))
    bass = v["bass"]
    v["phase"] += b*(.32+go*(.6+2.4*bass))
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.23):
        v["n"] += 1
        v.update(note=0., pitch=h.pitch, target=1.18*(h.pitch-.45)+.21*(-1)**v["n"])
    v["centre"] += (v["target"]-v["centre"])*(1-np.exp(-b/.076))
    # Compress two opposite bellows against the glass, kick the other two back.
    j, z = v["bench"], v["d"]
    a = z*v["pair"]*sign
    k = v["kick"]
    shove = bar(a-.84+min(2.,k*2.54), .27+.12*bass)*max(0.,1-k*.94)
    ribs = (a+.91)*(1.45+.75*bass)+.22*np.sin(v["phase"])
    slats = bar(ribs-np.rint(ribs),.105)
    rgb[j] += (shove*(.4+.65*go))[:,None]*c["copy"]
    rgb[j] += (slats*(.16+.54*go+.23*bloom))[:,None]*c["glass"]
    rgb[j] += (slats*e.air*(a>0)*go*.85)[:,None]*c["pin"]
    if early:
        rgb[j] *= .45
    rgb *= s.light*(.12+.88*wide)

    # Rock the slits in unison, then make one end of the image lag and spring past.
    i, rear = v["screen"], v["rear"]
    turn = (act%2 == 1) ^ f.pad["prism"].active
    u, side = v["axes"][turn]
    flex = f.knob["flex"]
    spring = np.sin(6.8*v["pluck"])*np.exp(-v["pluck"]*.85)
    wobble = (.10+.24*bass)*np.sin(v["phase"])+spring*.7
    centre = (.54*np.sin(t*.23)*(1-go)+v["centre"])*wide
    skew = (n//16%2 == 1) ^ (act>=2)
    image = u-centre*(side if skew else sign)-side*wobble*flex*wide
    image += rear*(.42*np.sin(t*.65)+centre)
    gap = abs(image)
    if act==3:
        gap = abs(gap-(.35+.4*bass)*go)
    # The reflected images are unevenly spaced, like an accordion being bent.
    dist = (.82+.18*bass+.17*side*np.cos(v["phase"])*flex)*(.25+.75*wide)
    dist *= 1-.59*max(0.,1-v["pluck"]/.9)
    order = np.maximum(1,np.rint(gap/dist))
    offset = gap-order*dist
    power = np.where(rear, (.10+.30*go)*((side==sign)|(bloom>.1))*(not early), 1.).astype(np.float32)
    opening = f.knob["aperture"]
    w = (.082+.026*go+.038*bloom)*opening
    count = 1+int(go>.47 and not early)+int(bloom>.3)
    mask = (order<=count)*(.32+.42*go+.23*bloom)
    if early:
        mask *= (side*sign*image>0)
    skewed = .11+.14*np.sin(v["phase"]+order)*flex if act>=2 else .125
    pink = bar(offset-skewed,w)*mask
    green = bar(offset+.13,w*.61)*mask*(.58+.28*bass)
    # The snare sends a separate, much larger pair through the existing fringes.
    shot = bar(gap-.15-2.04*v["clap"], .14+.06*go)*max(0.,1-.78*v["clap"])
    pink = np.maximum(pink,shot*(.43+.77*go))
    weight = power*s.light*(.14+.86*wide)*(1-.21*h.shine)
    strike = max(h.level, np.exp(-v["note"]/.36))
    size = (.13+.068*strike+.062*bloom)*opening*(.4+.6*wide)
    cut = bar(gap, size+.1)
    rim = bar(gap, size)
    core = bar(gap, size*.47)
    focus = power*s.hero_light*(.55+.45*wide)
    green = green*weight*(1-cut)+rim*focus*(.65+.23*strike)
    pink *= weight*(1-cut)
    pin = core*focus*(.21+.89*strike+.28*bloom)
    for k in range(3):
        rgb[i,k] = c["copy"][k]*pink+c["lens"][k]*green+c["pin"][k]*pin
    rgb *= min(1.,.15+3*f.energy)
