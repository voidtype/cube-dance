"""Pleasure Model. A lipstick point traces a sideways eight. Its horizontal
motion is mirrored in the overhead rail, its vertical motion in the hip
sockets, crossing twice per cycle. As the bass comes in the hips start to
catch on teeth. The drop strips the skin off, exposing red pistons with
pale pink ball joints. Then the two legs lock in opposition, then fold
double. In the breaks the model learns to move smoothly again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Pleasure Model - ring noord 150 mix", "artist": "Noisia/Former/ring noord", "bpm": 150.0, "seconds": 412}
SWATCHES = {"blood": "#ae0014", "lip": "#ff0055", "hot": "#ff1807", "pin": "#ffc5d1"}
KNOBS = {"sway": Knob(1.,.35,1.35), "ratchet": Knob(1.,.1,1.7)}
PADS = {"expose": Pad("hold","hot"), "dislocate": Pad("fire","pin")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    post = np.flatnonzero(a.post)
    rails = np.flatnonzero(cube.rails)
    joint = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("lead",305,550),
                post=post, y=y[post], right=x[post]>0, near=z[post]>0,
                inner=np.abs(x[post])<.89, out=np.abs(z[post])>.9,
                rails=rails, u=np.where(np.abs(x[rails])<np.abs(z[rails]),x[rails],z[rails]),
                top=y[rails]>0, side=np.abs(z[rails])<.75, front=z[rails]>.75,
                outside=(np.abs(y[rails])>.9), right_rail=x[rails]>0,
                joint=joint, cross=cube.diagonals[joint], bright=z[joint]>.94,
                pair=(x[joint]*y[joint]>0), fore=z[joint]>0,
                start=0, act=0, phase=0., shift=0., slot=-1, gear=0., catch=0.,
                kick=9., clap=9., note=9., pop=9., flip=False, pitch=.5, side_note=False, skin=0.)


def show(rgb, i, colour, a):
    j = np.flatnonzero(a>.006)
    loc, strength = i[j],a[j].astype(np.float32)
    for k in range(3):
        rgb[loc,k] += colour[k]*strength


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",305,550),start=0,act=0,phase=0.,shift=0.,slot=-1,
                 gear=0.,catch=0.,kick=9.,clap=9.,note=9.,pop=9.,skin=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats,act=s.drops-1,phase=0.,shift=0.,gear=0.,catch=0.)
        if f.track and f.track.phrase:
            v["act"] = max(0,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15)-1)
    n = e.beats-v["start"]
    reverse = n//8%2
    cross = n//16%2
    act = (s.scene+v["act"])%3
    blast = max(0.,min(1.,(10-s.since)/2))
    drive = max(s.drive,blast)
    bare = max(0.,1-min(1.,s.calm/5))
    motor = max(blast, float(f.pad["expose"].held),
                float(s.drops>0 and s.storm>.6)*drive)
    v["skin"] += (motor-v["skin"])*(1-np.exp(-b/(.09 if motor else 1.6)))
    mech = v["skin"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap or s.drop else v["clap"]+b
    v["pop"] = 0. if f.pad["dislocate"].pressed else v["pop"]+b
    if e.snap:
        v["flip"] = not v["flip"]
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.14 and v["note"]>.26):
        v.update(note=0., pitch=h.pitch, side_note=not v["side_note"])
    # Cut the motion into facets only where the sub is actually sounding.
    # Between kicks the ratchet advances by one tooth on a deep sixteenth.
    beat = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["kick"]%1.
    slot = int(beat*4)%4
    weight = min(1.,max(f.audio.bass,e.rumble))
    if slot!=v["slot"]:
        v["slot"] = slot
        if slot and weight>.19:
            v["gear"] += (1 if not reverse else -1)*(.09+.13*weight)
    v["catch"] += (v["gear"]-v["catch"])*(1-np.exp(-b/.064))
    v["phase"] += b*(.29+.49*drive+.33*mech)*(-1 if cross else 1)
    tension = min(1.,max(0.,1.-s.togo/16))
    lock = min(1.,(mech+.47*drive*min(1.,s.opened/96)+tension)*f.knob["ratchet"])
    a = v["phase"]
    target = np.rint(a*4/np.pi)*np.pi/4
    v["shift"] += (target-v["shift"])*(1-np.exp(-b/.052))
    a += lock*(v["shift"]-a)
    k,clap = v["kick"],v["clap"]
    pop = max(0.,1-v["pop"]/2)
    x = .59*np.sin(a)*f.knob["sway"]
    y = .47*np.sin(2*a)*f.knob["sway"]
    # Left/right crank. The lead note picks one socket and pulls a
    # split pin out of it. Kick pushes a piston from the boot to the hip.
    i,u,r,near = v["post"],v["y"],v["right"],v["near"]
    opposed = (act==1 and mech>.45) or bool(cross)
    sign = np.where(r,1.,-1.).astype(np.float32)
    pivot = y*(sign if opposed else 1.)+.09*sign
    pivot += sign*(.36*e.crack*(1 if v["flip"] else -1)+.5*pop)
    leg = np.where(r & opposed,-u,u)
    if act==2 and mech>.4:
        leg = np.abs(leg)*2-.75
    height = np.clip(pivot,-.56,.56)
    gap = np.abs(leg-height)
    focus = np.clip(.59+sign*x,.2,1.)
    line = np.where(near,1.,(.04+.65*drive)*v["out"])
    band = (.19+.12*weight+.065*blast)*f.size
    skin = np.clip((band-gap)*14,0,1)
    show(rgb,i,c["lip"],skin*focus*line*(1-.73*mech))
    # In place of the skin, two rods stop at the black bearing.
    stem = (leg<height-.12) & (leg>height-.45-.52*weight)
    steel = stem & (v["inner"] ^ bool(reverse))
    show(rgb,i,c["blood"],steel*line*(.12+.53*drive+.34*mech))
    show(rgb,i,c["hot"],(gap<band)*(gap>.09)*line*mech*(.68+.34*blast))
    ram = np.abs(leg+.69-min(1.,1.48*k)*(height+.69))
    show(rgb,i,c["hot"],(ram<.19+.075*blast)*line*max(0.,1-k)*(.68+.51*drive))
    show(rgb,i,c["pin"],(ram<.047)*near*max(0.,1-k*1.4)*drive)
    # The upper lip slides across the forehead. A clap shears it.
    j,w,top,front = v["rails"],v["u"],v["top"],v["front"]
    left = np.where(v["outside"],-1.,1.)
    shear = left*min(.53,.47*e.crack+.55*pop)*(-1 if reverse else 1)
    lip = np.abs(w-x-shear)
    jaw = np.abs(w+.75*x+shear)
    cut = np.where(top,lip,jaw)
    show(rgb,j,c["lip"],front*(cut<.17+.15*drive)*np.where(top,1.,.22+.78*bare)*(.69+.31*drive))
    show(rgb,j,c["pin"],front*top*(lip<.07)*(.64+.33*h.level))
    blade = np.abs(w-(1 if v["flip"] else -1)*(.71-2.25*clap))
    show(rgb,j,c["hot"],(blade<.21)*top*(front | v["side"])*(.52+.5*drive))
    # Offbeat hat is a comb between the teeth on the upper depth rails.
    hat = max(0.,1-abs(beat-.51)*5.7)*min(1.,e.air*3.8)
    comb = np.cos((19 if reverse else 26)*w+np.pi*cross)>.17
    show(rgb,j,c["pin"],v["side"]*top*comb*hat*.76)
    # Bass moves only the lower gearbox, in opposite directions on
    # either side. Every other phrase the gears double or mesh.
    spin = v["catch"]*np.where(v["right_rail"] ^ bool(cross),1.,-1.)
    tooth = w*(1.68+.53*(act==2))+spin
    groove = np.abs(tooth-np.rint(tooth))
    bottom = (~top) & (front | (v["side"] & ((v["right_rail"]==bool(reverse)) | (blast>.5))))
    show(rgb,j,c["blood"],bottom*(groove<.095+.14*weight)*(.13+.93*drive))
    show(rgb,j,c["hot"],bottom*(groove<.079)*weight*(.58+.44*drive))
    show(rgb,j,c["hot"],front*~top*(np.abs(np.abs(w)-1.48*k)<.18)*(.66+.46*drive))
    # Lock diagonal joints on the snare. The drop yanks the X out of
    # its rim and holds the two parts apart for two bars.
    m = v["joint"]
    select = v["pair"]==v["flip"]
    rim = v["bright"] & ~v["cross"]
    show(rgb,m,c["blood"],rim*(~select | (blast>.4))*(.61+.51*weight)*bare)
    show(rgb,m,c["lip"],v["cross"]*select*v["fore"]*(.24+.52*e.crack+.19*drive))
    show(rgb,m,c["hot"],v["cross"]*~select*max(mech*.76,blast,pop))
    show(rgb,m,c["pin"],rim*select*max(.66*blast,.74*pop))
    rgb *= s.light*(1-.82*tension)*(1-.17*h.shine)
    # A pitch change snaps a new pin into the facing post. A held tone
    # keeps the pin there while the rest of the linkage goes on moving.
    note = max(np.exp(-v["note"]/.46),.87*h.level if h.on else 0.)
    pos = np.clip((v["pitch"]-.5)*1.12,-.56,.56)
    pin = np.abs(u-np.where(r==v["side_note"],pos,-pos))
    bright = near*(r==v["side_note"])*s.hero_light
    # A black collar travels with the pin so the rod can't swallow it.
    collar = (pin<.25) & (pin>.125) & near & (r==v["side_note"])
    rgb[i[collar]] *= 1-.97*note
    show(rgb,i,c["lip"],(pin<.125)*bright*note)
    show(rgb,i,c["pin"],(pin<.125)*bright*note*1.38)
    show(rgb,i,c["pin"],(gap<.062)*near*focus*(.68+.28*mech)*s.hero_light*(~collar))
    rgb *= min(1.,.36+3*f.energy)
