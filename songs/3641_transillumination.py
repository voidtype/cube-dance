"""A torch cupped in a hand. Dark capillaries fork inside the warming fingers,
from the left wrist across the palm. Each high note lights the translucent
tip of one finger. A heartbeat runs along the two branches, a snare rolls
the knuckles. The hand opens once, throwing four blades of gold across
the frame. They fold back very slowly, leaving a pulse under the skin."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Light Through The Veins", "artist": "Jon Hopkins", "bpm": 127.0, "seconds": 558}
SWATCHES = {"palm": "#ff2511", "wine": "#ad0415", "amber": "#ff8e26", "beam": "#ffe499"}
KNOBS = {"spread": Knob(1., .55, 1.45), "warmth": Knob(1., .55, 1.55)}
PADS = {"unfold": Pad("fire","beam"), "cup": Pad("hold","wine")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Distance up the two branches of the front square. Their small
    # tributaries diverge on the three parallel tubes of each truss.
    ix = np.flatnonzero(z > -.44)
    x,y,z = x[ix],y[ix],z[ix]
    depth = (1-z)*.5
    lane = (g.lane[ix]-.5).astype(np.float32)
    path = (x+y+2)*.5+depth
    fork = np.where(y > x, 1., -1.).astype(np.float32)
    vein = path+.045*np.sin(10*path+lane)+lane*.25*np.sin(4.8*path)
    # Project the fan from a point just inside the heel of the hand.
    angle = np.arctan2(y+.67+.43*depth,x+.72+.23*depth)
    rays = (angle+.19*depth+.035*lane).astype(np.float32)
    digit = np.clip(np.floor((rays+.18)/.49),0,3).astype(np.int32)
    front = z>.7
    # Black creases widen and split; the fork can be seen in silhouette.
    cut = np.abs(np.sin(12*vein+fork*.6))
    split = np.abs(np.sin(17*vein+lane*1.7+.4*fork))
    skin = ((cut>.36)&((split>.40)|(cut>.88))&~cube.diagonals[ix])
    return dict(hero=Hero("lead",340,745), score=Score(fade=False),
                ix=ix,x=x,y=y,depth=depth,near=front,vein=vein,shaft=path,
                fork=fork,rays=rays,digit=digit,skin=skin,split=split,
                seam=np.abs(cut-.22),trim=cube.diagonals[ix],
                clock=0., opening=999., blood=0., roll=9., heat=0.,
                notes=np.zeros(4,np.float32),last=0, pitch=.4, note=9.,
                swell=0., hits=[],curl=0., drift=0., beat=0)


def band(x, width, blur):
    return np.clip((width-abs(x))/blur+.5,0,1)


def lay(rgb, shade, weight):
    for j in range(3):
        rgb[:,j] += shade[j]*weight


def render(f, out):
    v,c = f.state,f.colour
    rgb = np.zeros((len(v["ix"]),3),np.float32)
    if f.discontinuity:
        v.update(hero=Hero("lead",340,745), clock=0., opening=999., blood=0.,
                 roll=9., heat=0., hits=[], note=9., curl=0., drift=0., beat=0)
        v["notes"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear, f.dt/s.span
    v["clock"] += dt
    v["opening"] += dt
    if s.drop or f.pad["unfold"].pressed:
        v.update(opening=0.,beat=e.beats)
    age = v["opening"]
    n = e.beats-v["beat"]
    # Slow adaptation to the long crescendo. Even before the drums arrive
    # the high notes are visible through the seams.
    go = s.drive
    v["blood"] += (e.rumble-v["blood"])*(1-np.exp(-dt/.23))
    low = v["blood"]
    v["swell"] += (go-v["swell"])*(1-np.exp(-dt/5))
    heat = min(1.,.25+.54*v["swell"]+.21*min(1.,s.opened/384))
    v["heat"] += (heat-v["heat"])*(1-np.exp(-dt/(22 if heat>v["heat"] else 9)))
    warm = v["heat"]
    v["curl"] += (float(f.pad["cup"].held)-v["curl"])*(1-np.exp(-dt/.5))
    burst = min(1.,max(0.,(15-age)/6))
    wide = max(0.,1-age/176)**.8*(1-v["curl"])
    openhand = max(burst,wide)*(1-v["curl"])
    v["drift"] += dt*(.055+.095*go+.16*low)
    t = v["drift"]
    # Notes are assigned by pitch, repeated notes answer on a neighbour.
    v["notes"] *= np.exp(-dt/1.24)
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.135 and v["note"]>.25):
        finger = min(3,max(0,int(4*h.pitch)))
        if finger == v["last"]:
            finger = (finger+(1 if n//8%2 else -1))%4
        v.update(last=finger,pitch=h.pitch,note=0.)
        v["notes"][finger] = 1.
    if h.on:
        v["notes"][v["last"]] = max(v["notes"][v["last"]],h.level*.78)

    path, fork, vein = v["shaft"],v["fork"],v["vein"]
    side = v["near"]
    # Each lobe is the flesh between two creases. Bass makes the forks
    # spread apart, and front and back breathe at slightly different rates.
    off = (.18+.15*low)*np.sin(t*.68+fork*.98+v["depth"])
    u = (vein+off)*(.97+.12*np.sin(t*.19))+.12*np.sin(t*.25+vein*3)
    pad = np.cos(6.283*u)
    density = np.clip((pad-.22+.23*warm+.14*low)*3.3,0,1)
    tissue = v["skin"]*density
    fade = .23+.77*side
    root = np.clip((1.37+1.72*warm-path)*3.5,0,1)
    blood = tissue*root*(fade+.18*warm)*(1-.6*openhand)
    shade = (.29+.48*warm+.21*low)*f.knob["warmth"]
    lay(rgb,c["wine"],blood*shade)
    lay(rgb,c["palm"],blood*shade*np.clip(pad+.15,0,1)*(.32+.49*warm))
    seam = band(v["seam"],.058,.045)*side*(~v["trim"])
    lay(rgb,c["palm"],seam*(.27+.27*h.level+.14*low))

    # Each beat travels twice, the small reflected wave arriving later.
    if e.kick or s.drop:
        v["hits"] = v["hits"][-2:]+[0.]
    v["hits"] = [a+dt for a in v["hits"] if a<1.62]
    pulse = np.zeros_like(path)
    for a in v["hits"]:
        along = vein if n//32%2==0 else path+.18*fork
        gap = (.08+1.85*a)-along
        wave = band(gap,.13+.075*low,.13)+.52*band(gap-.57,.05,.08)
        np.maximum(pulse,wave*max(0.,1-a*.57),out=pulse)
    lay(rgb,c["palm"],pulse*v["skin"]*(.25+.69*go)*(.39+.61*side))
    v["roll"] = 0. if e.snap else v["roll"]+dt
    if v["roll"] < 1.5:
        q = v["roll"]
        swing = v["x"]*(1 if n//16%2 else -1)+.57*v["depth"]
        knuckle = band(swing+1.07-1.86*q,.27,.16)*np.clip(2*v["y"]+.2,0,1)
        lay(rgb,c["amber"],knuckle*(1-q/1.5)*(.21+.5*go)*v["skin"])
    # Close the fingers before the release without losing the melody.
    close = min(1.,max(0.,s.togo/8))
    rgb *= .29+.71*close

    # Silhouette of the fingers against the opening torch
    rgb *= 1-.84*openhand
    # Each ray pivots independently. Openings widen to the right as
    # the fingers unroll, then the gaps shrink until only fine seams remain.
    digit = v["digit"]
    order = digit.astype(np.float32)
    tilt = .072*np.sin(t*.47+order*1.4)+.038*np.sin(t*1.26)
    axis = .04+order*.49+tilt
    axis += (order-1.5)*(.135*(openhand-1)+.07*np.sin(age*.44)*wide)
    d = (v["rays"]-axis).astype(np.float32)
    note = v["notes"][digit]
    reach = np.clip((path-.18)*2.7,0,1)*(.27+.73*side)
    rays = band(d,(.012+.077*openhand+.014*note)*f.knob["spread"],.028)
    ember = rays*reach*(.35+.65*note)*(1-openhand)
    lay(rgb,c["amber"],ember*(.62+.38*close))
    if openhand:
        blade = rays*reach*(.82+.18*note)*openhand
        lay(rgb,c["beam"],blade)
        lay(rgb,c["amber"],band(abs(d)-.12,.017,.02)*openhand*reach*.76)
    # The tip moves on the struck note, and the previous three retain heat.
    tip = band(d,.036+.047*note,.044)*side*note
    lay(rgb,c["beam"],tip*(.47+.42*h.level)*(.55+.45*close))
    out[v["ix"]] = rgb*min(1.,.20+3.5*f.energy)
