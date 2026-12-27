"""Bunting in a shark's mouth. A violet string between lime gums gets yanked
on every clap. The kick hinges the jaw and every bark of the bass throws a
fresh pair of ivory fangs. At the drop they interlock, spitting scraps of flag
out behind them. When the shark comes back it bites from left and right."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rock The Party (Radio Edit)", "artist": "Jauz/Ephwurd", "bpm": 128.0, "seconds": 190}
SWATCHES = {"gum": "#9cff00", "tooth": "#f6ffd0", "flag": "#9110ff", "eye": "#d1ff26"}
KNOBS = {"Gape": Knob(1., .45, 1.5), "Fangs": Knob(1., .6, 1.4)}
PADS = {"Chomp": Pad("fire", "tooth"), "Roll": Pad("toggle", "flag")}


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    face = (z > .96)
    parts = []
    for axis, cross in ((y, x), (x, y)):
        # Hinge on two opposite edges. Inner and outer chords carry
        # offset rows of enamel so the tips overlap when the mouth shuts.
        i = np.flatnonzero(face & (abs(cross) > .96))
        j = np.flatnonzero((abs(axis) > .96) & (abs(cross) <= 1.01) & (z > .96))
        parts.append((i, axis[i], np.sign(cross[i]), abs(cross[i]) > 1.16,
                      j, cross[j], np.sign(axis[j]), abs(axis[j]) < 1.16))
    side = np.flatnonzero((abs(z) <= 1.001) & (abs(x) > .96) & (abs(y) > .96))
    return dict(score=Score(), hero=Hero("bass", 62, 292), parts=parts,
                side=side, d=1-z[side], bank=np.sign(x[side]*y[side]),
                after=np.zeros((cube.n,3),np.float32), drop=0, eye=np.flatnonzero(cube.diagonals & face), x=x, y=y, beat=0, bite=9., kick=9., snap=9., flick=1, jaw=1, t=0., low=0.,
                scraps=[], grit=cube.rng.random(len(side)).astype(np.float32))


def paint(rgb, i, tone, alpha):
    k = np.flatnonzero(alpha > .006)
    rgb[i[k]] += tone * alpha[k, None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v["after"].fill(0)
        v.update(hero=Hero("bass", 62, 292), bite=9., kick=9., snap=9., scraps=[], low=0., beat=0, drop=0)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(beat=e.beats, jaw=1, scraps=[], drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = max(s.drops, sum(p.kind == "chorus" and (not a or f.track.phrases[a-1].kind != "chorus")
                            for a,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1))
    n = e.beats-v["beat"]
    flip = n//8 % 2
    act = (s.scene+s.drops) % 3
    feast = max(0., min(1., (10-s.since)/2))
    go = max(s.drive, feast)
    roll = bool(v["drop"] and v["drop"]%2 == 0) ^ bool(s.scene%3 == 2 and s.storm>.65)
    i, y, sign, out, j, x, top, inner = v["parts"][int(roll ^ f.pad["Roll"].active)]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["flick"] *= -1
    if s.drop or h.note or f.pad["Chomp"].pressed:
        v["bite"] = 0.
        v["jaw"] *= -1
        v["scraps"] = v["scraps"][-2:] + [[0., v["jaw"]]]
    else:
        v["bite"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    v["t"] += b*(.22+.44*go+.6*e.lift)
    t, low = v["t"], v["low"]
    k, sn = v["kick"], v["snap"]
    kick = max(0., 1-k/.73)**2
    bite = max(0., 1-v["bite"]/.67)**1.6
    # Even without a drum there's a pair of teeth rocking on the front.
    rock = .14*np.sin(t*2.4)*sign
    if n//16%2:
        rock += .13*sign*v["jaw"]
    gape = (.54-.30*low-.10*feast)*(1-.94*bite)*f.knob["Gape"]
    centre = rock+.32*kick-.12*np.sin(t)
    above = y-centre > 0
    d = abs(y-centre)-gape
    tip = d + (.10*out-.05)*(2*above.astype(np.float32)-1)
    # One side surfaces first. Its mate rises in the next phrase.
    hunting = not v["drop"] and s.scene == 0
    gum = (d>.24) & (d<.52+.11*go)
    if hunting or s.calm>5:
        gum &= sign == (1 if flip else -1)
    eye = v["eye"]
    high = (v["x"] if roll else v["y"])[eye]>0
    paint(rgb,eye,c["eye"],high*(.37+.46*low)*(1-.48*e.crack))
    paint(rgb,i,c["gum"],gum*(.34+.41*go+.35*kick+.26*feast))
    # The bottom jaw pulls a second, broken row up with it.
    if k < .89:
        slash = abs(y+1.16-k*1.65)
        paint(rgb,i,c["flag"],(slash < .24)*(.92-k)*go)
    # Pennants have wide roots on the outer chord, narrow points inside.
    # A clap jerks the string through the teeth by half an edge.
    shift = v["flick"]*(.61*max(0.,1-sn)**2+.08)
    u = x*top if flip else x
    u = abs(u) if act == 2 else u
    phase = (u-shift)*(1.6+.42*(act==1)) + .31*t*top
    flag = abs(phase-np.rint(phase)) < (.30-.17*inner)
    torn = (abs(x)>.23+.4*low) | (s.storm<.63)
    if hunting:
        flag &= (top>0) if not flip else (top<0)
    paint(rgb,j,c["flag"],flag*torn*(.53+.34*go+.26*e.crack))
    pull = abs(u*v["flick"]+1.1-min(2.4,sn*3.3))
    paint(rgb,j,c["gum"],(pull<.33)*max(0.,1-sn)*1.15)
    if feast or s.storm>.6:
        row = x*(2.15 if not flip else 3.1)+.25*top+.22*v["jaw"]
        paint(rgb,j,c["gum"],(abs(row-np.rint(row))<.29)*(.43*s.storm+.48*feast))
    # Scraps travel down the four depth rails in opposite pairs.
    side, depth = v["side"], v["d"]
    for scrap in v["scraps"]:
        scrap[0] += b
        age, bank = scrap
        tail = 1.48*age-depth-.31*(v["bank"]!=bank)
        cut = (tail>0)&(tail<.41+.22*go)&((tail<.24)|(tail>.37))
        paint(rgb,side,c["flag"], cut*max(0.,1-age*.41)*(.26+.68*go))
    v["scraps"] = [p for p in v["scraps"] if p[0]<2.1]
    off = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3.)
    paint(rgb,side,c["tooth"], (v["grit"]>.76)*off*.86)
    if feast:
        paint(rgb,side,c["gum"],(abs(depth-1.+.51*v["bank"]*np.cos(s.since*np.pi))<.31)*feast)
    rgb *= s.light*(.16+.84*min(1., max(0.,s.togo/8)))*(1-.19*bite)
    # The leading pair stays white for as long as the bass growls.
    lead = sign == v["jaw"]
    width = (.18+.085*h.level+.18*bite+.14*feast)*f.knob["Fangs"]
    enamel = (tip>-.04)&(tip<width)
    rgb[i] *= (1-.87*enamel.astype(np.float32))[:,None]
    paint(rgb,i,c["tooth"], enamel*(.36+.62*bite+.31*h.level+.20*feast)*(.45+.55*lead)*s.hero_light)
    rgb *= min(1.,.14+3*f.energy)
    # Short persistence on the bright enamel and eyes damps rapid double hits.
    after = v["after"]
    after *= np.exp(-b/.19)
    np.maximum(after, rgb, out=after)
    rgb *= .58
    rgb += .42*after
