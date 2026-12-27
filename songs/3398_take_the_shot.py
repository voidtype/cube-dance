"""Pilobolus, the marksman fungus. Lemon bladders swell on glass stems and lean towards
a little moving lamp. Each pitched call knocks the lamp to a new position. Kicks squeeze
sap along the floor, bass pumps the bladders and claps shake beads off the ceiling.
A single cap takes flight, then volleys from alternate banks, then crossfire. Each cap
leaves a black bite in the lamp until a fresh bulb slides in. The last volley runs backwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Take The Shot", "artist": "Rootkit", "bpm": 125.0, "seconds": 232}
SWATCHES = {"lemon": "#ffec04", "sap": "#a3a900", "glass": "#f5ffe1", "rind": "#e6ff23"}
KNOBS = {"swell": Knob(1, .55, 1.55), "range": Knob(1, .35, 1.18)}
PADS = {"shoot": Pad("fire", "glass"), "twins": Pad("toggle", "lemon")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Unfold the two posts and the lintel into one continuous firing line.
    along = np.where(np.abs(x) < np.abs(z), x, z)
    sides = cube.rails & (np.abs(x) > np.abs(z))
    upright = cube.posts | cube.corners
    high = cube.rails & ~sides & (y > 0)
    u = np.where(high, 1.5 + .5*x, np.where(x < 0, .5+.5*y, 2.5-.5*y))
    arch = np.flatnonzero((upright | high) & ((z>0) | (np.abs(x)+np.abs(z)>1.90)))
    foot = np.flatnonzero(cube.rails & (y < 0) & ((z>.68) | (sides & (z>-.32))))
    dew = np.flatnonzero(sides & (y > 0))
    return dict(score=Score(), hero=Hero("lead", 325, 1190), arch=arch, u=u[arch],
                post=upright[arch], side=np.sign(x[arch]), up=(y[arch]+1)*.5,
                outer=np.abs(x[arch])+np.abs(z[arch])>1.84, front=z[arch]>0,
                foot=foot, root=along[foot], dew=dew, depth=z[dew],
                facing=np.where(z[foot]>.68, 1., .52).astype(np.float32),
                time=0., kick=9., snap=9., age=9., lamp=1.5, aim=1.5, low=0.,
                bank=1, shots=[], holes=[], start=0, act=0, pitch=.5)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 325, 1190), shots=[], holes=[], start=0, act=0,
                 kick=9., snap=9., age=9., low=0., lamp=1.5, aim=1.5)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["age"] += dt
    if s.drop:
        v.update(start=e.beats, act=s.drops, holes=[], shots=[])
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    flip, pair = n//8%2, n//16%2
    full = min(1., max(0., (12-s.since)*.5))
    play = max(full, s.drive)
    battle = s.storm > .56 and v["act"] > 0
    back = v["act"] >= 3 and (s.scene%3 == 1)
    tension = max(0., 1-s.togo/16)
    low = v["low"] = v["low"] + (e.rumble-v["low"])*(1-np.exp(-dt/.14))
    call = h.note or (h.on and v["age"]>.28 and abs(v["pitch"]-h.pitch)>.20)
    if call or s.drop:
        v.update(pitch=h.pitch, age=0.)
        v["aim"] = 1.5 + f.knob["range"]*(.12+.25*h.pitch)*(1 if v["lamp"]<=1.5 else -1)
    if v["age"]>1.5:
        v["aim"] = 1.5+.32*f.knob["range"]*np.sin(v["time"]*(.34+.44*play))
    v["lamp"] += (v["aim"]-v["lamp"])*(1-np.exp(-dt/(.25 if play>.5 else .48)))
    lamp = v["lamp"]
    # The ground contracts round the stalks, then releases an inner pair of ripples.
    r = v["root"]
    d = np.abs(r) if not pair else .84-np.abs(r)
    k = v["kick"]
    sap = (.075+.105*low+.05*full)*(.75+.25*play)
    seed = np.abs(d-.55-.13*np.sin(1.5*v["time"]+3*r))<sap
    pulse = np.abs(d-min(.82,k*1.6))
    kick = (pulse<.17)*max(0.,1-k)*play
    weight = v["facing"]
    rgb[v["foot"]] += c["sap"]*(weight*seed*(.42+.57*play))[:,None]
    rgb[v["foot"]] += c["lemon"]*(weight*kick*.69)[:,None]
    # A clap throws back the two sprays. Hats catch droplets between the kicks.
    z, a = v["depth"], v["snap"]
    bead = np.abs(z-(.84-2.5*a))<.37
    hat = max(0.,1-5*abs(f.audio.beat-.5))*min(1.,3*e.air)
    drops = (np.abs(np.sin(12*z+flip*1.57))<.39)*hat
    rgb[v["dew"]] += c["rind"]*(bead*max(0.,1.1-a)*play*.58)[:,None]
    rgb[v["dew"]] += c["glass"]*(drops*.46)[:,None]

    u, post, sign, front = v["u"], v["post"], v["side"], v["front"]
    reach = np.where(front,1.,.04+.13*play+.26*full).astype(np.float32)
    high = .26+.26*low+.16*tension+.10*play
    lean = sign*(lamp-1.5)*(.52 if not pair else -.42)
    crown = high + lean + .075*np.sin(1.6*v["time"]+sign*2.4+front*1.3)
    if back:
        crown = 1-crown
    height = v["up"]
    gap = height-crown
    size = (.076+.034*low+.025*full+.03*tension)*f.knob["swell"]
    skin = np.abs(gap)
    root = post & (gap < -size) & v["outer"] & (height>.06)
    power = .38+.22*play+.12*full
    body = post*(skin<size)*power
    glint = (skin<.032)*v["outer"]*post*(.34+.21*e.thump)
    # A thin lit lip separates each black cap from the dark.
    lip = post*(np.abs(gap-size-.055)<.019)*power
    shot = s.drop or f.pad["shoot"].pressed or (battle and (call or (e.kick and v["age"]>.65)))
    if shot:
        v["bank"] *= -1
        both = f.pad["twins"].active or (v["act"]>=3 and not flip) or (pair and s.scene%2)
        for bank in ((-1,1) if both else (v["bank"],)):
            end = lamp if bank<0 else 3-lamp
            base = high + bank*(lamp-1.5)*(.52 if not pair else -.42)
            v["shots"].append([0., bank, base, end])
        v["shots"] = v["shots"][-6:]
    recoil = (np.abs(np.minimum(u,3-u)-1+.95*a)<.115)*max(0.,1-1.45*a)*play
    wake = np.zeros_like(u)
    for one in v["shots"]:
        age, bank, base, end = one
        one[0] += dt
        if age<.44<=one[0]:
            v["holes"] = v["holes"][-3:]+[[0., .086*((len(v["holes"])+1)%4-1.5)]]
        path = u if bank<0 else 3-u
        dist = end-(end-base)*(min(1.,age/.44) if back else max(0.,1-age/.44))
        lag = (dist-path)*(-1 if back else 1)
        tail = np.clip(1.1-lag*1.9,0,1)*(lag>=0)*max(0.,min(1.,(.91-age)*2.2))
        wake = np.maximum(wake,tail)
        body *= np.where(sign==bank,min(1.,age*1.9),1.)
    v["shots"] = [p for p in v["shots"] if p[0]<.91]
    stems = root*(.39+.35*play)
    streak = glint+.80*wake
    dim = s.light*(1-.66*tension**2)
    rgb *= dim
    # Dark spores stick to the moving bulb and dissolve over three beats.
    dist = np.abs(u-lamp)
    radius = .105+.068*h.level+.05*full
    bulb = (dist<radius)*(.48+.36*max(h.level,np.exp(-v["age"]/.3)))
    for hole in v["holes"]:
        hole[0] += dt
        bulb *= np.where(np.abs(u-lamp-hole[1])<.031, min(1.,max(0.,hole[0]-2)),1.)
    v["holes"] = [p for p in v["holes"] if p[0]<3]
    edge = (dist>=radius)&(dist<radius+.034)
    gold = (body+lip+.42*recoil)*dim
    silver = streak*dim+bulb*s.hero_light
    for j in range(3):
        rgb[v["arch"],j] = reach*(c["sap"][j]*stems*dim + c["lemon"][j]*gold
                                  + c["glass"][j]*silver + c["rind"][j]*edge*s.hero_light)
    # Keep overlapping volleys from adding up to a broad white blink.
    np.minimum(rgb, .69+.16*full, out=rgb)
    rgb *= min(1.,.21+3*f.energy)
