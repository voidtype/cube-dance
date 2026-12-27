"""Red paper lanterns at the river steps. Each clear tone sets a flame afloat
along the near bank. The bass tilts the water and stretches their reflections,
the kick sends out rings and the snare pulls the pleats apart in the current.
First the reflections slip free. Then the whole river runs overhead.
Finally the two banks fold together, flame touching flame."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Evening Red", "artist": "Hugh Hardie", "bpm": 174.0, "seconds": 271}
SWATCHES = {"paper":"#ff0927", "fold":"#aa003c", "silk":"#ff5673",
            "wick":"#ffdfae", "water":"#14487a"}
KNOBS = {"current": Knob(1,.2,2.1), "pleats": Knob(1,.55,1.5)}
PADS = {"float": Pad("fire","wick"), "invert": Pad("toggle","paper")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    post = np.flatnonzero(g.post & ((z>0)|(x<0)))
    # The long edges of each bank, joined through the two front joints.
    u = np.where(z>np.abs(x),x,np.where(-z>np.abs(x),4-x,np.sign(x)*(2-z)))
    banks = []
    for sign in (-1,1):
        i = np.flatnonzero(~g.post & (y*sign>0) & (z>-.47))
        banks.append((i,u[i],g.grain[i],cube.diagonals[i],z[i]>.74))
    return dict(score=Score(), hero=Hero("lead",285,620), post=post, x=x[post],
                y=y[post], z=z[post], lane=g.lane[post].astype(np.float32),
                banks=banks, flow=0., t=0., low=0., kick=8., snap=9., count=0,
                turn=0., boats=[], launch=99., wave=1, note=0)


def light(rgb,i,tone,w):
    j = np.flatnonzero(w>.006)
    idx, value = i[j], w[j].astype(np.float32)
    for ch in range(3):
        rgb[idx,ch] += tone[ch]*value


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,620), boats=[], launch=99., count=0,
                 kick=8., snap=9., turn=0., low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v["count"] = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["count"] = max(1,sum(p.kind=="chorus" and (not i or phrases[i-1].kind!="chorus")
                                  for i,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.18))
        v["launch"] = 0.
    else:
        v["launch"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.kick:
        v["wave"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.25))
    v["t"] += dt
    t,k,a,low = v["t"],v["kick"],v["snap"],v["low"]
    r,n = v["launch"],v["count"]
    free = min(1.,max(0.,(13-r)/4))
    go = max(s.drive,free)
    v["flow"] += dt*f.knob["current"]*(.14+.21*go+.31*low)
    drift = v["flow"]
    both = n>=3 and (r<20 or s.storm>.54)
    upside = (n==2 and s.calm<6) != f.pad["invert"].active
    v["turn"] += (float(upside)-v["turn"])*(1-np.exp(-dt/.43))
    act = (s.scene+n)%3
    # A lantern occupies one post. Its thin ribs close up at both caps.
    i,x,z = v["post"],v["x"],v["z"]
    y = v["y"]*(-1 if upside else 1)
    phase = drift+1.7*x+2.2*z
    water = -.11+.12*np.sin(phase)+.23*low*x*np.sin(.72*drift)
    lift = (.34+.105*np.sin(.66*t+x*2)+.14*e.thump*go)
    if act==1:
        lift += .105*x*np.cos(.42*t)
    if n==1 and r<10:
        lift += .14*np.sin(r*1.52)
    if both:
        water *= .28
        lift = .27-.16*np.cos(r*np.pi*.5)
    # Crossing the water at inversion, the two sets of lights exchange places.
    pivot = abs(1-2*v["turn"])
    centre = (water+lift)*pivot
    size = (.152+.054*low+.055*free+.034*go)*f.knob["pleats"]
    d = (y-centre)/size
    rib = np.cos(9*d+.52*np.sin(phase))
    front = np.where(z>0,1.,.09+.26*go)
    body = np.clip((1-np.abs(d))*13,0,1)*front
    light(rgb,i,c["paper"],body*(.61+.32*go)*(.70+.3*rib))
    light(rgb,i,c["silk"],body*(rib>.76)*(.36+.25*free))
    light(rgb,i,c["wick"],(np.abs(d)<.19)*front*(.40+.44*h.level+.13*free))
    # Broken water images. A snare rips them downwards one strip at a time.
    slip = .22*np.sin(7*v["lane"]+phase)*e.crack
    reach = .17+.13*low+.095*go
    reflection = (water-lift if both else water-.22-.15*low)-slip
    if n==1 and r<10:
        reflection -= .22*np.cos(1.52*r+x)
    streak = np.abs(y-reflection)
    ripple = np.sin(y*(22+8*go)+4*drift+4*v["lane"]+6*slip)
    rip = np.clip((reach-streak)*12,0,1)*(ripple>.08-.32*free)*front
    light(rgb,i,c["fold"] if not free else c["paper"],rip*(.65+.39*go))
    light(rgb,i,c["silk"],rip*(ripple>.68)*(.35+.29*free))
    light(rgb,i,c["wick"],(streak<.075)*front*free*.74)
    light(rgb,i,c["water"],(np.abs(y-water)<.045)*front*.85)
    light(rgb,i,c["silk"],(np.abs(y-water+.84*a)<.108)*front*max(0.,1-a)*go*.72)
    # A ring skips across the lower rails. On the opposite bank the stationary
    # pin lights break into long moving ribbons when the drums come in.
    for top,(ix,u,grain,lace,near) in enumerate(v["banks"]):
        river = top==int(upside)
        current = u if river else -u
        glint = np.sin(7*current-2*drift+1.4*np.sin(current*3+drift))
        if river or both:
            dist = np.abs(current-.54*v["wave"])
            ring = np.abs(dist-2.27*k)
            light(rgb,ix,c["silk"],np.clip((.29-ring)*8,0,1)*max(0.,1-k*.57)*(.31+.63*go))
            light(rgb,ix,c["water"],(glint>.42)*(grain<.36+.38*low)*(.56+.43*go))
            light(rgb,ix,c["paper"],(glint>.81)*(grain<.81)*(.45+.31*go))
        else:
            shiver = (np.cos(12*u+drift)>.14)
            light(rgb,ix,c["fold"],(glint>.23)*shiver*(.27+.48*go))
            light(rgb,ix,c["silk"],(np.abs(np.abs(u)-1.63*a)<.26)*max(0.,1-a*.64)*go*.85)
        light(rgb,ix,c["paper"],lace*(.22+.59*go)*near*(np.sin(t*.65+u)>-.36))
        if free:
            light(rgb,ix,c["silk"],(glint>.5)*free*.79)
    build = .13+.87*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.18*h.shine)
    # Each note gets its own paper boat, launched from the near edge. When the
    # river turns the old flames stay where they were until carried out of sight.
    if s.drop or h.note or f.pad["float"].pressed:
        v["note"] += 1
        way = 1 if v["note"]%2 else -1
        v["boats"] = v["boats"][-3:]+[[way*(h.pitch-.5)*1.34,way,0.,int(upside)]]
        if s.drop:
            v["boats"].append([0.,-way,0.,1-int(upside) if n>1 else 0])
    for boat in v["boats"]:
        boat[2] += dt
        boat[0] += dt*boat[1]*(.12+.17*low+.1*go)*f.knob["current"]
        ix,u,_,_,_ = v["banks"][boat[3]]
        gap = (u-boat[0])*boat[1]
        fade = min(1.,max(0.,1-boat[2]/3.9))**1.35*s.hero_light*build**.48
        light(rgb,ix,c["paper"],np.clip((.26-np.abs(gap+.1))*8,0,1)*fade)
        light(rgb,ix,c["wick"],np.clip((.088+.048*h.level-np.abs(gap))*22,0,1)*fade)
    v["boats"] = [b for b in v["boats"] if b[2]<3.9]
    rgb *= min(1.,.22+3*f.energy)
