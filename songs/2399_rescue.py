"""Perfect (Exceeder). An orange lifeboat goes over a wave as high as the house.
The synth fires pink distress flares, pitched along the opposite bow of the frame.
Kicks lift the surf, claps tear off spray and the bass draws the trough back out.
At the drop the searchlight meets the flare and they surf back together. Next
time they cleave the sea in opposite directions, trailing two luminous wakes."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Perfect (Exceeder) - Vocal Club Mix", "artist": "Mason, Princess Superstar",
        "bpm": 128.0, "seconds": 399}
SWATCHES = {"boat": "#ff5504", "lamp": "#fff6b4", "flare": "#ff2486",
            "sea": "#008a84", "surf": "#27ffdd", "keel": "#163acb"}
KNOBS = {"swell": Knob(1., .5, 1.4), "wake": Knob(1., .25, 1.65)}
PADS = {"signal": Pad("fire", "flare"), "rescue": Pad("fire", "lamp")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Unfold the front arch in edge lengths. The depth rails belong to the sea.
    face = np.flatnonzero((z > .74) & (cube.posts | (y > .74) | cube.corners))
    u = np.where(y > abs(x), .5*x, np.sign(x)*(1-.5*y))
    floor = np.flatnonzero((y < -.74) & ~cube.posts & (z > -.53))
    posts = np.flatnonzero(cube.posts & ((z>0) | (x>0)))
    sides = np.flatnonzero(cube.rails & (y > 0) & (abs(z) < .74))
    return dict(hero=Hero("lead", 312, 770), score=Score(), face=face, u=u[face],
                floor=floor, sea=(x+.73*z)[floor], weight=(.6+.4*z)[floor],
                posts=posts, up=.5+.5*y[posts], side=np.sign(x[posts]), front=z[posts]>0,
                sides=sides, mist=(z+.6*x)[sides], fleck=cube.rng.random(len(sides)),
                clock=0., wave=0., kick=9., clap=9., meet=99., pitch=.4, call=9.,
                shot=0, start=0, bass=0., flip=1.)


def bar(d, r):
    return np.clip((r-np.abs(d))*48+.5, 0, 1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",312,770), kick=9., clap=9., meet=99., call=9.,
                 clock=0., wave=0., shot=0, start=0, bass=0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, clock=0., flip=1. if s.drops%2 else -1.)
    if s.drop or f.pad["rescue"].pressed:
        v["meet"] = 0.
    else:
        v["meet"] += b
    age = v["meet"]
    ride = np.clip((11-age)/3, 0, 1)
    go = max(s.drive, ride)
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    low, k, clap = v["bass"], v["kick"], v["clap"]
    n = e.beats-v["start"]
    act, answer = (s.scene+s.drops)%4, n//8%2
    v["wave"] += b*(.07+.18*go+.16*low)*(-1 if n//16%2 else 1)
    t, w = v["clock"], v["wave"]
    v["call"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["call"]>.24) or f.pad["signal"].pressed:
        v.update(shot=v["shot"]+1, call=0., pitch=h.pitch)
    hit = max(np.exp(-v["call"]/.46), h.level*.77)
    side = v["flip"]*(-1 if n//32%2 else 1)
    swell = f.knob["swell"]
    # Oblique rollers fold against each other on the floor. Bass pulls the
    # darker band out from under a narrow lip of foam.
    i, q = v["floor"], v["sea"]
    phase = (q*(1.22 if act in (1,2) else .83)-w)
    if answer:
        phase = abs(q-.26)*1.31+w
    d = phase-np.floor(phase)
    strength = (.36+.53*go+.27*ride)*v["weight"]
    floor = c["sea"]*((d < .22+.25*low+.08*ride)*strength)[:, None]
    rgb[i] = floor+c["surf"]*((d < .049+.085*e.thump)*strength*(.36+.57*go))[:, None]
    # On a kick the wave stands up. In later phrases the two sides break
    # alternately, or break over the boat from above.
    i, y = v["posts"], v["up"]
    lift = min(1.,k*2.3)
    crest = .14+.16*np.sin(3*w+v["side"]*1.9)+swell*(.19*low+.51*go*lift)
    if act == 2:
        crest = np.where(v["side"]>0, 1-crest, crest)
    elif act == 3:
        crest = 1-crest
    power = (.36+.64*v["front"])*(.38+.55*go+.28*ride)
    if answer:
        power *= np.where(v["side"]==1-2*(n%2), 1., .53)
    water = c["sea"]*(bar(y-crest+.1,.10+.104*low)*power)[:,None]
    water += c["surf"]*(bar(y-crest,.035+.047*go)*power*(.48+.65*np.exp(-k/.58)))[:,None]
    # A clap breaks over both shoulders and scatters across the depth beams.
    splash = max(0.,1-clap/1.1)
    rgb[i] = water+c["surf"]*(bar(y-.86+clap*.71,.14)*power*splash)[:,None]
    i = v["sides"]
    foam = np.cos(8*v["mist"]+5*w+v["fleck"]*2)
    rgb[i] += c["surf"]*((foam>.67-.56*splash)*(.17+.76*splash+.28*e.air)*go)[:,None]
    build = .22+.78*min(1., max(0.,s.togo/8))
    rgb *= s.light*build*(1-.24*hit)
    # The two ends of the arch are troughs. Hold at the crest then plunge.
    u, i = v["u"], v["face"]
    period = 8 if go>.45 else 16
    heave = .5+.5*np.cos(2*np.pi*t/period+.33*np.sin(4*np.pi*t/period))
    pos = side*(.16+.96*heave+.13*low-.15*e.thump)
    distress = -side*(.32+.78*v["pitch"]+.21*(v["shot"]%2)-.14*min(1.,v["call"]*3))
    if s.togo < 8:
        pos *= max(.07,s.togo/8)
        distress *= max(.07,s.togo/8)
    if age < 11:
        surge = min(1.,age/1.65)
        sail = -v["flip"]*np.sin(min(1.,age/2)*1.57+max(0.,age-2)*.81)*1.08
        pos += (sail-pos)*ride
        partner = -sail if s.drops%2==0 else sail+.33*v["flip"]*surge
        distress += (partner-distress)*ride
        for sign in (-1,1):
            gap = sign*u-abs(sail)
            rgb[i] += c["surf"]*(bar(gap,.15+.105*ride)*ride*s.light*.78)[:,None]
    hull = (u-pos)*side
    length = (.18+.14*go+.12*ride)*f.knob["wake"]
    trail = np.clip(1-(hull-.17)/length,0,1)*(hull>.17)
    arch = rgb[i]
    arch += c["keel"]*(trail*.94*build*s.light)[:,None]
    body = bar(hull,.17+.045*go+.025*ride)
    beam = bar(hull+.09,.047+.028*h.level)
    flare = u-distress
    call = bar(flare,.065+.105*hit+.085*ride)
    corona = bar(abs(flare)-.21-.2*min(1.,v["call"]),.044)*hit
    light = s.hero_light*(.5+.5*build)
    arch *= (1-.99*np.maximum(body,call))[:,None]
    arch += c["boat"]*(body*(.82+.31*go)*(1-.78*call)*light)[:,None]
    arch += c["flare"]*((call*(.62+.6*hit+.31*ride)+corona)*light)[:,None]
    rgb[i] = arch+c["lamp"]*((beam+bar(flare,.032)*hit*.66)*light)[:,None]
    rgb *= min(1.,.17+3*f.energy)
