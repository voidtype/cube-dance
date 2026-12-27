"""Two phone books open towards each other. Butter yellow from the left, rose from
the right, each syllable flicking a leaf into the other book. The singer's place
is marked with an ivory ribbon. Bass bends both spines and a kick tugs them apart.
The chains strain, then break instead. The next pull comes from the bottom, then
both ways at once. Even when the covers fall away the pages stay interleaved."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Stuck with U (with Justin Bieber)", "artist": "Ariana Grande, Justin Bieber",
        "bpm": 119.35, "seconds": 228}
SWATCHES = {"butter": "#ffca29", "rose": "#ff5397", "cloth": "#b4154a",
            "ribbon": "#fff3db", "chain": "#91acde"}
KNOBS = {"overlap": Knob(1, .4, 1.55), "tug": Knob(1, 0, 1.65)}
PADS = {"turn": Pad("fire", "ribbon"), "snap": Pad("fire", "chain")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    return dict(score=Score(), voice=Hero("voice", 285, 996), x=x, y=y, z=z,
                leaves=np.flatnonzero(cube.rails & (np.abs(x) < np.abs(z))),
                chains=np.flatnonzero(cube.rails & (np.abs(x) >= np.abs(z))),
                spines=np.flatnonzero(cube.posts), ends=np.flatnonzero(cube.corners),
                time=0., page=0, turns=[], pitch=.45, last=9., pull=9., rip=99.,
                clap=9., edition=0, start=0, weight=0., seam=0.)


def ink(rgb, i, colour, strength):
    j = np.flatnonzero(strength > .01)
    rgb[i[j]] += colour * strength[j, None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice", 285, 996), turns=[], page=0, last=9., pull=9.,
                 rip=99., clap=9., edition=0, start=0, weight=0., seam=0.)
    h = v["voice"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    v["time"] += dt
    v["pull"] = 0. if e.kick else v["pull"] + dt
    v["clap"] = 0. if e.snap else v["clap"] + dt
    v["weight"] += (e.rumble - v["weight"]) * (1 - np.exp(-dt / .16))
    if s.drop:
        v.update(edition=s.drops, start=e.beats, pull=0.)
        if f.track and f.track.phrase:
            v["edition"] = max(1, sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                                      for j, p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    v["rip"] = 0. if s.drop or f.pad["snap"].pressed else v["rip"] + dt
    t, n, edition = v["time"], e.beats-v["start"], v["edition"]
    burst = max(0., min(1., (11-s.since)/2))
    go = max(s.drive, burst)
    bass = v["weight"]
    tug = np.exp(-v["pull"]*2.8)*f.knob["tug"]
    slap = np.exp(-v["clap"]*2.2)
    rip = v["rip"]
    both = edition >= 3 and s.storm > .55
    reverse = (n//16 + edition//2) % 2
    # Each sung attack picks up a leaf. The next starts while this one is falling.
    v["last"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"]) > .21 and v["last"] > .38) or f.pad["turn"].pressed:
        v.update(page=v["page"]+1, last=0., pitch=h.pitch)
        side = 1 if (v["page"]+reverse)%2 else -1
        v["turns"] = v["turns"][-3:] + [[0., side]]
    note = max(h.level, np.exp(-v["last"]*2.5))
    shift = .18*np.sin(t*np.pi/8) + .19*(v["pitch"]-.5)
    v["seam"] += (shift-v["seam"])*(1-np.exp(-dt/.32))
    # Two blocks approach over the opening bars. The solid outer parts
    # keep their colour while the seam opens into alternating signatures.
    bound = min(1., .045*t + .04*v["page"])
    wide = (.12 + .26*bound + .18*bass + .28*burst - .11*tug)*f.knob["overlap"]
    i = v["leaves"]
    x, y, z = v["x"][i], v["y"][i], v["z"][i]
    seam = v["seam"] * (np.sign(y) if n//8%2 else 1)
    u = (x-seam) * (1-.14*tug)
    spacing = 3 + (s.scene+edition)%2 + .6*burst
    leaf = (spacing*u+.22*np.sign(y)+.22*slap+.18*np.sin(t*1.55)) % 1
    join = np.abs(u) < wide
    yellow = np.where(join, leaf < .5, u < 0)
    space = np.where(join, (leaf*2)%1 < .79, (np.abs(u)-wide > .04))
    reach = np.abs(u) > .59*(1-bound)
    cover = np.where(y>0, 1., .73+.24*go)
    back = np.where(z>0, 1., .47*burst*join)
    paper = reach*space*cover*back*(.39+.17*go+.24*burst+.14*tug)
    ink(rgb, i, c["butter"], paper*yellow)
    ink(rgb, i, c["rose"], paper*~yellow)
    # A clasp on each corner. The snare flings the clasps open.
    j = v["ends"]
    a, b, d = v["x"][j], v["y"][j], v["z"][j]
    metal = f.cube.diagonals[j]
    strength = (d>0)*(((a*b>0)==bool(n//8%2)) | (rip<1.6))*(.28+.35*bass+.38*tug+.22*burst)
    ink(rgb, j, c["cloth"], strength*(~metal)*burst)
    ink(rgb, j, c["butter"], strength*metal*(a<0))
    ink(rgb, j, c["rose"], strength*metal*(a>0))
    ink(rgb, j, c["chain"], slap*metal*(d>0)*(b>0 if not reverse else b<0)*(.28+.6*go))
    # Bass bows the spines, with the inside binding sliding further than the outside.
    j = v["spines"]
    a, b, d = v["x"][j], v["y"][j], v["z"][j]
    high = (abs(a) > .92)
    bow = (.26*bass+.25*tug)*np.sign(a)*(1-b*b)
    centre = .36*np.sin(.78*t)*(-1 if reverse else 1)
    fold = b+bow*(high*1.7-.56)-centre*np.where((n//8)%2, np.sign(a), 1)
    width = .13+.12*go+.16*bass+.21*burst
    book = (abs(fold)<width) * (d>0)
    # As the chains break the leaves fan right round the vertical bindings.
    fringe = (d>0)*(abs(fold)>width+.10)*(abs(fold)<width+.54)
    if burst:
        stripe = (b*3.4+min(1.,rip/3)+.17*tug)%1
        ink(rgb, j, c["rose"], fringe*(stripe<.39)*burst)
        ink(rgb, j, c["butter"], fringe*(stripe>.54)*burst)
    ink(rgb, j, c["butter"], book*(a<0)*(.52+.38*tug))
    ink(rgb, j, c["rose"], book*(a>0)*(.62+.38*tug))
    ink(rgb, j, c["cloth"], (abs(fold)>width+.055)*(abs(fold)<width+.13)*(d>0)*.8*(1-burst))
    clasp = abs(abs(b)-(.76-.72*min(1., v["clap"]*1.8)))<.14
    ink(rgb, j, c["chain"], clasp*slap*(d>0)*(.28+.62*go))
    # A row of links stretches from each spine into the distance. Two
    # broken halves recoil, then whip down or up the near binding.
    l = v["chains"]
    side, depth = v["y"][l], (1-v["z"][l])*.5
    selected = (side>0) == bool(edition%2)
    stretch = .38*tug + .25*bass
    links = ((depth*(7-stretch*2)+.35*slap)%1 < .60)
    ready = min(1., max(0., (16-s.togo)/8))
    chain = links*(selected | both | (ready>.5))*(.52*ready+.44*tug*go)*(depth<.75)
    if rip < 8:
        gap = abs(depth-.48)
        chain = links*(gap>min(.59, max(0., (rip-.65)*.37)))*(.98-.26*gap)*(selected | both)
        recoil = 1.05-1.25*max(0., rip-.85)
        dist = abs((abs(b) if both else b*(1 if edition%2 else -1))-recoil)
        ink(rgb, j, c["chain"], (dist<.31)*(d>0)*max(0.,min(1.,3-rip)))
        ink(rgb, l, c["ribbon"], (abs(gap-max(0.,rip-.65)*.37)<.085)*(selected | both))
    ink(rgb, l, c["chain"], chain)
    build = .24+.76*min(1., max(0.,s.togo/8))
    rgb *= s.light*build*(1-.18*note)
    # Keep the ribbon and the turning edge brighter than the print.
    for turn in v["turns"]:
        turn[0] += dt*(.87+.32*go)
        age, sign = turn
        tip = sign*(.88-1.35*(1-(1-min(1.,age))**2))
        edge = abs(x-tip)
        ink(rgb, i, c["ribbon"], (edge<.102)*(z>0)*((y>0)==(sign>0) if not both else 1)
            *max(0.,1-age*.93)*s.hero_light)
    v["turns"] = [q for q in v["turns"] if q[0]<1.]
    mark = abs(b-(v["pitch"]-.5)*1.3)
    voice = (d>0)*(((a>0)==bool((v["page"]+reverse)%2)) | both)
    ink(rgb, j, c["ribbon"], voice*(mark<.12+.15*note)*(.4+.7*note)*s.hero_light)
    rgb *= min(1., 3.5*f.energy)
