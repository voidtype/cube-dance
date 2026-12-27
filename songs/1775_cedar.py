"""Callback. A bent cedar boomerang with two ivory cuts in each blade.
The lead flicks it from hand to hand. It rolls away over a shoulder, goes
missing for a beat and a half, then whips back twice as fast. Only its
blue slipstream marks the path home. The drop comes from behind at head
height, caught hard against the front uprights. Next time two cross in flight.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Callback", "artist": "Krakota", "bpm": 174.0, "seconds": 248}
SWATCHES = {"cedar": "#ff330e", "cut": "#fff2bd", "air": "#009cd3", "grain": "#ff821e"}
KNOBS = {"spin": Knob(1., .35, 2.), "wingspan": Knob(1., .65, 1.3)}
PADS = {"recall": Pad("fire", "cut"), "twin": Pad("toggle", "cedar")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    depth = cube.rails & (abs(x) > abs(z))
    # Perimeter in edge lengths. Corners are whole elbows, never gaps.
    u = np.where(abs(x) > abs(y), np.where(x > 0, 1.5-y*.5, 3.5+y*.5),
                 np.where(y > 0, .5+x*.5, 2.5-x*.5))
    faces = []
    for front in (z > 0, z < 0):
        i = np.flatnonzero(~depth & front)
        faces.append((i, u[i], x[i], y[i], cube.posts[i], cube.diagonals[i]))
    i = np.flatnonzero(depth)
    return dict(faces=faces, rail=(i, (1-z[i])*.5, np.sign(x[i]), np.sign(y[i])),
                hero=Hero("lead", 325, 890), score=Score(), flight=0., turn=0., lap=0,
                flick=0., kick=9., catch=9., hand=1, wind=0., bass=0., start=0, drops=0)


def ink(rgb, i, tone, strength):
    j = np.flatnonzero(strength > .012)
    rgb[i[j]] += strength[j, None]*tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 325, 890), flight=0., lap=0, turn=0., flick=0.,
                 kick=9., catch=9., bass=0., start=0, drops=0)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(flight=0., lap=0, turn=0., start=e.beats, drops=s.drops)
        if f.track and f.track.phrase:
            v["drops"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    twin = (v["drops"] >= 2 and s.storm > .5) != f.pad["twin"].active
    hit = min(1., max(0., (10-s.since)/2))
    go = max(s.drive, hit)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    slap = e.snap or f.pad["recall"].pressed
    v["catch"] = 0. if slap else v["catch"]+b
    if slap:
        v["hand"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.17))
    bass = v["bass"]
    v["wind"] += b*(.14+.55*bass+.23*go)
    v["flick"] = 1. if h.note or s.drop else v["flick"]*np.exp(-b/.44)
    # Lengthen each successive cast. The turn accelerates on the way home.
    length = (8, 12, 16, 20)[v["lap"]%4]
    v["flight"] += b
    if v["flight"] >= length:
        v["lap"] += 1
        v["flight"] = 0.
        length = (8, 12, 16, 20)[v["lap"]%4]
    if f.pad["recall"].pressed:
        v["flight"] = length-2.
    left = length-v["flight"]
    away = 2. < left < 3.5
    returning = left <= 2.
    way = (1-2*(n//16%2)) * (-1 if f.reverse else 1)
    pace = (.18+.68*go+.54*v["flick"])*(1.95 if returning else 1.)
    if not f.freeze:
        v["turn"] += b*way*pace*f.knob["spin"]
    spin = v["turn"]
    # Pull the elbow into a corner during the catch.
    hub = spin + (round(spin)-spin)*np.exp(-v["catch"]*3)
    width = (.52+.10*h.level+.065*hit)*f.knob["wingspan"]
    air = v["wind"]
    mirror = n//8%2
    i, d, side, high = v["rail"]
    drift = .47+.34*np.sin(air*2.1+side*(1.3+mirror)+high)
    reach = .053+.10*bass+.025*hit
    wake = np.clip((reach-abs(d-drift))*35,0,1)
    ink(rgb,i,c["air"],wake*((side*high>0) | (hit>.5))*(.21+.56*go)*(.58+.42*bass))
    # Overhead whirr from the hats, low kick thrown from both wrists.
    ink(rgb,i,c["cut"],(high>0)*(abs(d-drift-.18)<.047)*min(1.,e.air*2.4)*go)
    k = v["kick"]
    ink(rgb,i,c["grain"],(high<0)*(abs(d-.98*k)<.165)*go*.92)
    if hit:
        back = (1.-d if v["drops"]%2 else d)
        ink(rgb,i,c["cedar"],(abs(back-(s.since*.74)%1.35)<.14)*hit)
    for rear, (i, u, x, y, post, cross) in enumerate(v["faces"]):
        power = .3 if rear else 1.
        # The kick kicks the grip up from the floor. The snare closes
        # fingers from above and below, changing hands on each crack.
        grip = abs(y+.81-min(2.6,k*2.36))
        ink(rgb,i,c["grain"],post*(grip<.32)*go*.87*power*((x*v["hand"]<0) | (not rear)))
        centre = .38 if not mirror else -.23
        fingers = abs(abs(y-centre)-max(0.,.92-v["catch"]*1.65))
        ink(rgb,i,c["air"],post*(x*v["hand"]>0)*(fingers<.25)*max(0.,1-v["catch"])*power)
        # A curled wake on the inside of the throw, broken by the lacing.
        curl = abs((u+air*(1 if mirror else -1)+rear*.5+1)%2-1)
        fan = (curl < .095+.19*bass+.055*hit) & ~cross & (not rear)
        ink(rgb,i,c["air"],fan*power*(.32+.34*go))
        # The far end sees the throw just before it disappears. A second
        # drop puts the second blade in the opposite hand, turning against it.
        strength = (.54 if 3.5 <= left < 5.5 or (hit and not twin) else 0.) if rear else 1.
        if away and not hit:
            strength = 0.
        for j in range(1+int(twin and not rear)):
            angle = (2-hub if j else hub) + rear*1.25
            if not strength:
                continue
            gap = abs((u-angle+2)%4-2)/(width*(.84 if j else 1.))
            blade = np.clip((1-gap)*28,0,1)
            marks = ((gap>.67)&(gap<.74)) | (gap>.85)
            flash = max(v["flick"], h.level, .65*hit)
            tint = c["grain"] if j else c["cedar"]
            mask = blade*strength*(.60+.29*flash)
            rgb[i] *= (1-.88*mask[:,None])
            ink(rgb,i,tint,mask*(~marks))
            ink(rgb,i,c["cut"],mask*(marks | (gap<.055+.16*flash))*(.49+.32*flash))
        # The callback. A high, straight cut followed by a low counter-cut.
        if s.since < 2.6:
            t = s.since - (.32 if not rear else 0.)
            dy = abs(y-.38+.14*x)
            if twin:
                dy = np.minimum(dy,abs(y+.38+.14*x))
            cut = (dy<.28)*min(1.,max(0.,(t+.32)*5))*max(0.,1-t*.62)
            ink(rgb,i,c["cut"],cut*power*.76)
            ink(rgb,i,c["cedar"],cross*(y>0)*power*max(0.,1-t*.55))
    rgb *= (.28+.72*min(1.,f.energy*3.7))*s.hero_light*(.17+.83*min(1.,max(0.,s.togo/8)))
