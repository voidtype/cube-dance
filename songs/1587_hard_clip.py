"""Stompbox as a distortion pedal. A pair of orange lobes rolls on the posts,
with the clean signal reflected on the rails. The jaws close on the build.
A treaded boot stamps the signal square on the drop. The riff punches a hot
slot from side to side. On alternate drops the floor stamps back at the boot."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Stompbox - Spor Remix", "artist": "The Qemists", "bpm": 172.0, "seconds": 343}
SWATCHES = {"cone": "#ff5500", "coil": "#e52203", "edge": "#ffad19", "clip": "#fff0bd"}
KNOBS = {"distort": Knob(1., .25, 1.7), "travel": Knob(1., .45, 1.55)}
PADS = {"stomp": Pad("fire", "clip"), "rectify": Pad("toggle", "edge")}


def setup(cube):
    a = Place(cube)
    x, y, z = a.x, a.y, a.z
    post = np.flatnonzero(a.post)
    rail = np.flatnonzero(cube.rails)
    return dict(score=Score(), riff=Hero("lead", 300, 985), a=a, post=post, rail=rail,
                u=np.where(abs(x[rail]) < abs(z[rail]), x[rail], z[rail]),
                side=np.abs(x[rail]) > np.abs(z[rail]), trim=np.flatnonzero(a.corner),
                depth=np.where(z > .69, 1., np.where(z < -.69, .09, .49)).astype(np.float32),
                wave=0., low=0., stomp=9., crack=9., hit=9., pitch=.5, foot=1, call=1, start=0, take=0)


def band(x, r):
    return np.clip((r-np.abs(x))*34+.5, 0, 1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(riff=Hero("lead", 300, 985), wave=0., low=0., stomp=9., crack=9.,
                 hit=9., pitch=.5, foot=1, call=1, start=0, take=0)
    h, a = v["riff"], v["a"]
    s = v["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, take=s.drops, foot=-1, wave=0.)
        if f.track and f.track.phrase:
            v["take"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    answer, split = n//8 % 2, n//16 % 2
    act = (n//32 + max(0, v["take"]-1)) % 4
    double = (v["take"] in (2,4)) ^ f.pad["rectify"].active
    blast = min(1., max(0., (10-s.since)/2))
    drive = max(s.drive, blast)
    hard = min(1., (.22*drive+.78*s.storm)*f.knob["distort"])
    v["low"] += (min(1., max(e.rumble, f.audio.bass))-v["low"])*(1-np.exp(-db/.14))
    bass = v["low"]
    v["wave"] += db*(.51+drive*(.9+1.4*bass))*f.knob["travel"]*(-1 if answer else 1)
    v["hit"] += db
    if h.note or (h.on and abs(h.pitch-v["pitch"]) > .19 and v["hit"] > .26):
        v.update(hit=0., pitch=h.pitch, call=-v["call"])
        v["wave"] += .46*(-1 if answer else 1)
    if e.kick or s.drop or f.pad["stomp"].pressed:
        v.update(stomp=0., foot=-v["foot"])
    else:
        v["stomp"] += db
    v["crack"] = 0. if e.snap else v["crack"]+db
    k, r = v["stomp"], v["crack"]
    boot = max(0., min(1., (1.24-k)*2.1))
    snap = max(0., 1-r/1.07)
    gain = (.33+.49*drive+.17*blast)*(.72 if not s.drops and s.opened<16 else 1.)
    press = min(1., max(0., (12-s.togo)/12))
    # The sine clips flat against the two stops. A narrow black gap
    # between the clipped face and its echo makes the compression visible.
    i = v["post"]
    y, x, z = a.y[i], np.sign(a.x[i]), np.sign(a.z[i])
    phase = v["wave"] + (z<0)*1.85
    sine = np.sin(phase + x*(1.5 if act in (0,2) else .64))
    jaw = .57 - .27*hard - .2*press
    centre = np.clip(sine*(.48+.34*bass+.56*hard), -jaw, jaw)
    if split:
        centre *= x
    width = .125+.08*bass+.055*drive
    off = y-centre
    twin = double or act == 2
    if twin:
        off = np.abs(y)-(.21+abs(centre))
        width *= .71
    body = band(off, width)
    lip = band(abs(off)-width, .027+.023*e.thump)
    power = gain*v["depth"][i]
    rgb[i] += c["cone"]*(power*body)[:,None]+c["edge"]*(power*lip)[:,None]
    # Heavy sole, then rebound. The snare throws the lower jaw back up.
    down = (x == v["foot"]) | (blast>.1) 
    sole = .76-1.42*min(1., (k/.51)**1.65)+.41*max(0., k-.51)
    shoe = (abs(y) if double else y)-sole*(.55 if double else 1.)
    if double:
        shoe -= .41
    heel = band(shoe, .185)*down*boot*(z>0)
    teeth = (band(shoe, .072)+band(shoe-.18,.036))*down*boot*(z>0)
    kick = max(gain, float(f.pad["stomp"].pressed))
    rgb[i] += (c["coil"]*heel[:,None]+c["clip"]*teeth[:,None]*.68)*kick
    recoil = band(y+.79-1.62*min(1.,r*1.3),.14)*snap*power
    rgb[i] += c["edge"]*recoil[:,None]
    # Rails are the oscilloscope trace. Bass fattens the lobes and
    # distortion makes the half waves into solid alternating rectangles.
    j = v["rail"]
    u, side = v["u"], v["side"]
    sign = np.sign(a.y[j])
    q = u*(1.0 if not split else sign)
    cycles = (3.55, 5.3, 6.9, 4.55)[act]
    wave = np.sin(q*cycles + v["wave"]*np.where(side,-1.,1.) + (a.z[j]<-.8)*1.5)*sign
    cut = .92-.20*bass-.16*hard
    lobe = np.clip((wave-cut)*(4+18*hard),0,1)
    power = gain*v["depth"][j]*np.where(side,(sign*np.sign(a.x[j])*(1-2*answer)>0)*drive,1.)
    trace = c["cone"]*(power*lobe)[:,None] + c["edge"]*(power*band(wave-cut,.042))[:,None]
    # Thud on the floor splits out from the toe, clap cuts across the roof.
    floor = band(abs(u-.27*v["foot"])-min(.92,k*1.3),.18)*boot*(sign<0)
    roof = band(u*(1-2*answer)+.76-1.56*min(1.,1.65*r),.29)*snap*(sign>0)
    rgb[j] += trace+c["edge"]*((floor+roof)*power*1.1*(~side))[:,None]
    i = v["trim"]
    lug = (a.x[i]*v["foot"]>0) ^ (a.y[i]>0)
    rubber = np.where(lug, max(e.thump,blast), max(e.crack,.49*blast))
    rgb[i] += c["coil"]*(v["depth"][i]*rubber*(.25+drive)*(f.cube.diagonals[i] | ((blast>.1) & lug)))[:,None]
    rgb *= s.light*(1-.77*press)*(1-.2*h.shine)
    # Every new pitch punches a slot in the front. A double stomp prints
    # its negative at the opposite height, with a black border around it.
    i = v["post"]
    level = max(h.level, np.exp(-v["hit"]/.54))
    slot = (v["pitch"]-.5)*1.14
    d = y-slot*(x*v["call"] if double else 1.)
    mask = (z>0)*((x==v["call"]) | double | (blast>.2))
    hit = band(d,.105+.14*level)*mask
    rgb[i] *= (1-band(d,.18+.15*level)*mask*level)[:,None]
    rgb[i] += c["clip"]*(hit*level*1.2*s.hero_light)[:,None]
    rgb *= min(1.,.14+3*f.energy)
