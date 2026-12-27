"""A striped silver drumfish drums on the left. An olive bass across the tank
opens a great black mouth on the low notes. They sidle closer, lips almost
touching. Gulp! Now the silver hoops beat INSIDE the green fish, punching
out through its scales. In the break it coughs up its dinner. The next
bite splits the bass into twins, drumming at opposite ends of the tank."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "We Love Drum & Bass", "artist": "Teddy Killerz/Serum/P Money", "bpm": 175.0, "seconds": 165}
SWATCHES = {"scale": "#92c8f7", "ring": "#f4fffe", "olive": "#a4c323", "lip": "#ffca36",
            "deep": "#006776", "fin": "#43bb72"}
KNOBS = {"gape": Knob(1, .25, 1.6), "swim": Knob(1, .35, 1.7)}
PADS = {"gulp": Pad("fire", "lip"), "drumroll": Pad("hold", "scale")}


def setup(cube):
    a = Place(cube)
    x, y, z = a.x, a.y, a.z
    # One edge per unit. Zero is where the two noses meet over the crowd.
    u = np.arctan2(x, y).astype(np.float32)*(2/np.pi)
    tank = np.abs(z) > .91
    use = np.flatnonzero((z>.91) | (tank & ~a.corner) | ((np.abs(z)<.74) & ~a.corner) | cube.diagonals)
    return dict(use=use, score=Score(), hero=Hero("bass", 48, 202), mc=Hero("voice", 330, 990),
                front=(z[use]>.91), back=(z[use]<-.91) & ~a.corner[use], water=(np.abs(z[use])<.74) & ~a.corner[use], u=u[use], depth=(1-z[use])*.5,
                upper=y[use]>0, right=x[use]>0, lace=cube.diagonals[use],
                t=0., k=9., sn=9., gulp=99., jaw=0., swim=0., side=1, n=0, start=0)


def wrap(d):
    return d - 4*np.rint(d*.25)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(k=9., sn=9., gulp=99., jaw=0., swim=0., t=0., start=0,
                 hero=Hero("bass", 48, 202), mc=Hero("voice", 330, 990))
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    mc = v["mc"].hear(f.audio, e, f.dt, s.span)
    if s.drop or f.pad["gulp"].pressed:
        v.update(gulp=0., swim=0., start=e.beats)
        if s.drop:
            v["n"] = s.drops
            if f.track and f.track.phrase:
                v["n"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2)
    else:
        v["gulp"] += b
    g = v["gulp"]
    n = e.beats-v["start"]
    fan = np.clip((10-g)/2, 0, 1)
    drive = max(s.drive, fan)
    full = g<10 or (g<999 and s.drops and s.storm>.58 and s.calm<5)
    twins = full and (v["n"]%2==0 or s.scene%3==2)
    v["t"] += b
    t = v["t"]
    v["k"] = 0. if e.kick or g==0 or (f.pad["drumroll"].held and e.beat) else v["k"]+b
    v["sn"] = 0. if e.snap or (f.pad["drumroll"].held and v["k"]<.5<=v["k"]+b) else v["sn"]+b
    if e.snap:
        v["side"] *= -1
    if h.note:
        v["jaw"] = 1.
    v["jaw"] += (h.level-v["jaw"])*(1-np.exp(-b/.17))
    jaw = min(1., v["jaw"]*f.knob["gape"])
    k, sn = v["k"], v["sn"]
    u, front, back, depth = v["u"], v["front"], v["back"], v["depth"]
    hit = np.exp(-k/.48)
    tension = max(0., 1-s.togo/16)
    power = (.52+.29*drive+.21*fan)*(1-.16*mc.shine)
    def ink(tone, mask, gain):
        ids = v["use"][np.flatnonzero(mask)]
        for j, value in enumerate(c[tone]*gain):
            rgb[ids,j] += value

    # A clap knocks the bubbles off the gills. First one bank, then both,
    # leaving only a row of small bubbles on the bottom in still water.
    side = (v["right"] == (v["side"]>0)) ^ v["upper"]
    water = v["water"]
    foam = np.abs(depth-(.09+.76*sn))
    ink("scale", water & (foam<.09) & (side | bool(full)), .48+.4*drive)

    ripple = np.sin(depth*22 - t*2.4 + v["right"]*2.5)
    ink("deep", water & (ripple>.89) & (side | (fan>.55)), .47+.48*e.rumble)
    ink("ring", v["lace"] & front & side, .85*e.crack)
    # The snare splits at the waterline, racing along the roof and floor.
    arc = np.abs(np.abs(wrap(u - (n//8%2))) - 1.94*sn)
    ink("fin", front & (arc<.135), .55+.34*drive)
    ink("ring", front & (arc<.055), .9)
    if full:
        # Dive on the kick, coast on the sub, then turn against the current.
        direction = -1 if n//16%2==0 else 1
        v["swim"] += direction*b*(.135+.19*jaw+.34*hit+.33*fan)*f.knob["swim"]
        nose = v["swim"]
        if s.scene%3==1:
            nose = 1.35*np.sin(nose)
        length = (.79 if twins else 1.54) + .23*hit + .13*fan
        d = wrap(direction*(nose-u)-.65)+.65
        if twins:
            d -= 2*np.rint((d-.43)/2)
        drum = np.abs(d-length*.56)
        # A dim reflection trails half an edge behind, with broken scales.
        wake = np.abs(wrap(nose-direction*.88-u))
        ink("deep", back & (wake<.88) & (np.sin(17*wake-t)>.0), .86)
        ink("olive", back & (np.abs(wake-.56)<.09+fan*.07), .42+fan*.31)
        ink("fin", water & (np.abs(wrap(nose-u))<.54) & (depth<.64+.22*hit), .67)
        if fan:
            ink("fin", v["lace"] & (depth>.5) & side, .65*fan)
    else:
        # The drumfish dodges. Its three black bands squeeze together on a kick.
        sway = (.14+.18*drive)*np.sin(t*.58*f.knob["swim"]+.4*e.crack)
        centre = -.92+sway*(1-tension)+.25*tension
        drum = np.abs(wrap(u-centre))
        bars = np.cos((u-centre)*18/(1+.32*hit))
        ink("scale", front & (drum<.56+.11*hit) & (bars>-.46), power*.72)
        ink("ring", front & (np.abs(wrap(u-centre-.39))<.049), 1.)
        ink("deep", back & (drum<.69) & (bars>.04), .44+.48*drive)
        ink("scale", front & (np.abs(wrap(u-centre+.69+.09*np.sin(4*t)))<.075), power)
        nose = (.32-.12*sway-.25*tension)+.13*np.cos(t*.8)
        d = wrap(u-nose-.5)+.5
        length = 1.11+.12*jaw
    # Stripe down the flank, forked tail and a gold eye behind the upper lip.
    mouth = (.085+.42*jaw)*(.55 if twins else 1)
    body = front & (d>.05) & (d<length)
    stripe = (d/length>.49) & (d/length<.63)
    ink("olive", body & ~stripe, power)
    ink("fin", body & stripe & v["lace"], power*.7)
    ink("ring", body & (np.abs(d-.19)<.052), .88)
    ink("fin", front & (np.abs(d-length-.14-.065*np.sin(t*4))<.09), power)
    if full:
        ink("scale", body & (drum<.22+.11*hit) & (np.cos(32*drum-4*t)>-.22), .68+.3*hit)
    # Two sharp pressure rings on every low hit, pumping through the belly.
    shock = np.abs(drum-.09-.85*k)
    ink("ring", front & ((shock<.098) | (np.abs(shock-.22)<.042)), .78+.18*drive)
    ink("scale", back & (shock<.09), .18+.52*drive)
    if full and fan:
        ink("olive", front & (np.abs(wrap(u-nose-2))<.52) & v["lace"], .78*fan)
    rgb *= s.light*(1-.83*tension)
    # A syllable rattles the teeth. Keep the inside of the mouth black.
    rgb[v["use"][front & (d<0) & (d>-mouth)]] = 0.
    lips = front & (np.minimum(np.abs(d),np.abs(d+mouth))<.065+.032*mc.level)
    rgb[v["use"][lips]] = c["lip"]*(.72+.39*jaw)*s.hero_light
    ink("ring", lips & (np.sin(64*d)>.18), (.32*mc.level+.64*np.exp(-mc.since/s.span/.23))*s.hero_light)
    rgb *= min(1., .27+3*f.energy)
