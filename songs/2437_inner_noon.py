"""The girl faces right. A heartbeat runs under a midnight outline from her chin to her
temples. Her sun climbs past the ear into the brow and the tune escapes through three
little openings, ear, eye and parted lips. The snare makes her blink.
At noon the outline burns away into gold. Her hair lifts off the back of her head
in streaming rays. The second noon splits the sun into two contrary crescents."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Girl With The Sun In Her Head", "artist": "Orbital", "bpm": 129.95, "seconds": 626}
SWATCHES = {"night": "#101f9e", "iris": "#2056ff", "heat": "#ff2900", "ray": "#ff9800", "light": "#fff4ac"}
KNOBS = {"corona": Knob(1, .55, 1.55), "wind": Knob(1, .25, 2)}
PADS = {"blink": Pad("fire", "iris"), "noon": Pad("hold", "ray")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Signed distance from the crown down either cheek to the chin.
    rail = np.abs(y) > np.abs(x)
    line = np.where(rail, np.where(y>0, x, np.sign(x)*(4-abs(x))), np.sign(x)*(2-y))
    front = np.flatnonzero(z>.77)
    outer = (z[front] > .96) & (np.maximum(abs(x[front]),abs(y[front]))>.96) & ~cube.diagonals[front]
    lane = np.zeros(cube.n, np.float32)
    for j, run in enumerate(cube.runs):
        lane[run] = (j*.382)%1
    locks = np.flatnonzero((z<=.77) & ((z>-.78) | (x<-.74) | (y>.74)))
    root = np.where(z[locks]>-.78, .82-z[locks], 1.60+1-np.abs(line[locks]%2-1))
    return dict(hero=Hero("lead", 315, 1000), score=Score(), front=front, u=line[front],
                outer=outer, diag=cube.diagonals[front], locks=locks, root=root, lane=lane[locks],
                high=y[locks]>0, left=x[locks]<0, t=0., wind=0., rise=0., start=0, passage=0,
                kick=9., blink=9., glow=np.zeros(3), note=0, noon=0., bass=0., turn=0.)


def band(d, w):
    return np.clip((w-np.abs(d))*32+.5,0,1)


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9., blink=9., t=0., wind=0., start=0, passage=0, rise=0., noon=0., bass=0., turn=0.,
                 hero=Hero("lead",315,1000))
        v["glow"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, noon=1., turn=0., passage=s.drops)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["passage"] = sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                               for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    count = e.beats-v["start"]
    act, swap, answer = s.scene%4, count//8%2, count//16%2
    burst = min(1.,max(0., (12-s.since)/4))
    go = max(s.drive,burst)
    target = max(burst, float(f.pad["noon"].held), max(0., (s.storm-.5)*2) if s.drops else 0.)
    v["noon"] += (target-v["noon"])*(1-np.exp(-b/.65))
    sun = v["noon"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["blink"] = 0. if e.snap or f.pad["blink"].pressed else v["blink"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.16))
    low = v["bass"]
    v["t"] += b
    v["turn"] += b*(.11+.19*sun+.085*low)
    v["wind"] += b*f.knob["wind"]*(.07+.19*go+.25*sun+.17*e.air)
    v["rise"] = min(1.,v["rise"]+b*(.004+.009*go))
    t = v["t"]
    fold = v["passage"]>0 and v["passage"]%2==0
    i,u = v["front"],v["u"]
    # Between verses the sun settles behind a different part of the forehead.
    centre = -2.2+2.7*v["rise"]+.48*np.sin(t*.077)+.53*np.sin(t*.031)
    centre = centre*(1-e.lift) + 1.18*e.lift
    arc = v["turn"]
    orbit = (1.18*np.cos(arc), 1.7*np.sin(.5*arc), .7+1.26*np.sin(arc),
             1.52*np.cos(arc)+.38*np.sin(3*arc))[act]
    centre += (orbit-centre)*sun
    dist = np.abs(u-centre)
    if fold and sun>.25:
        dist = np.abs(np.abs(u)-(1.69+.93*np.cos(arc*.83)))
    width = (.29+.30*low+.14*h.level+.11*go+sun*(.46 if fold else 1.08))*f.knob["corona"]
    # The jaw and temple pulse twice, the second beat shorter and cooler.
    pulse = 4-abs(u)-3.9*v["kick"]
    heart = band(pulse,.32+.12*low)+.53*band(pulse+1.14,.14)
    blink = v["blink"]
    lids = np.abs(u-1.62)
    lash = band(lids-.13-2.8*blink,.27)*max(0.,1-blink)
    outline = (v["outer"] | (v["diag"] & (abs(u)<1.6)))*(1-sun)
    profile = outline*(.62+.29*go+.17*np.sin(2*u-.31*t))*(lids>.24)
    face = c["night"]*profile[:,None]
    face += c["iris"]*((heart*(.25+.48*go)+lash*.76)*(1-.92*sun))[:,None]
    corona = band(dist,width)
    rim = band(dist-width-.15,.041+.07*e.thump)
    face *= (1-corona[:,None])
    face += c["heat"]*((corona*.78+rim*.59)*(.67+.33*go))[:,None]
    face += c["ray"]*(band(dist,width*.60)*(.33+.21*h.level+.22*sun))[:,None]
    face += c["light"]*(band(dist,width*.18)*(.45+.26*h.level))[:,None]
    # Separate locks leave the crown, travelling at different speeds and lengths.
    wind,r,lane = v["wind"], v["root"],v["lane"]
    phase = r*(1.18+.47*answer)+lane*.62-wind
    if fold and sun>.35:
        phase = np.where(v["high"],phase,phase+2*wind)
    strand = phase-np.floor(phase)
    reach = .32+.65*go+.77*low+sun*(1.1+.41*np.sin(arc))
    stream = np.clip((reach-r+.41*lane)*7,0,1)*np.clip((.19+.10*sun-strand)*11,0,1)
    stream *= np.where(v["left"] | (v["high"]==bool(swap)),1.,sun*.56)
    tail = c["iris"]*(.47-.44*sun) + c["ray"]*(.84*sun)
    rgb[v["locks"]] = tail*(stream*(.55+.35*go+.22*low))[:,None]
    # A snap combs light from the temple to the ends.
    comb = band(r-3.45*blink,.16)*(.19+.43*go)*(lane>.39)
    rgb[v["locks"]] += (c["light"] if sun>.45 else c["iris"])*comb[:,None]
    build = .22+.78*min(1.,max(0.,s.togo/8))
    rgb[i] = face
    rgb *= s.light*build*(.85+.15*go+.16*burst)
    # High notes open the eye, lower ones the mouth. Repeats answer in the ear.
    v["glow"] *= np.exp(-b/.52)
    if h.note:
        slot = 1 if h.pitch>.42 else 2
        v["note"] = 0 if v["note"]==slot else slot
        v["glow"][v["note"]] = 1.
    v["glow"][v["note"]] = max(v["glow"][v["note"]],h.level*.76)
    for j,at in enumerate((-1.95,1.62,2.54)):
        hot = v["glow"][j]
        gap = abs(u-at)
        if j==1:
            gap = gap+max(0.,.18-blink)
        if j==2:
            gap = abs(gap-.115-.08*low)
        opening = band(gap,.044+(.05 if j==2 else .16)*hot)
        rgb[i[gap<.098+(.05 if j==2 else .16)*hot]] *= .08
        marked = i[opening>.15]
        rgb[marked] = (c["ray"]*.48+c["light"]*(hot*.91))*s.hero_light*build**.5
    rgb *= min(1.,.18+3.4*f.energy)
