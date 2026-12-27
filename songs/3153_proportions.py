"""Being Human. Cobalt dividers measure the reach of two hands and two feet.
A red, breathing copy pulls away from the engraved pose. The bass holds its
previous outline in place as a second pair of arms and legs. At the first
drop the whole study cartwheels. Later the two figures tumble opposite ways,
then the red one tries to step exactly into the blue one's footprints."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Being Human", "artist": "Silent Witness", "bpm": 174.0, "seconds": 348}
SWATCHES = {"rule": "#155aff", "chalk": "#61cfff", "pulse": "#ff270b",
            "flesh": "#ff6848", "bone": "#ffe8d2"}
KNOBS = {"reach": Knob(1,.35,1.5), "tumble": Knob(1,.25,2)}
PADS = {"cartwheel": Pad("fire","flesh"), "pose": Pad("hold","chalk")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # One unit of angle from the crown to the upper right corner.
    face = np.flatnonzero(abs(z)>.74)
    a = (np.arctan2(x[face],y[face])*4/np.pi).astype(np.float32)
    depth = np.flatnonzero(abs(z)<=.74)
    notch = abs(4*a-np.rint(4*a))
    return dict(hero=Hero("bass",42,174), score=Score(), face=face, a=a,
                rear=z[face]<0, etch=(z[face]<-.92)&(np.maximum(abs(x[face]),abs(y[face]))>.92), lace=cube.diagonals[face],
                ticks=(notch<.105)&(abs(y[face])>.94),
                depth=depth, z=z[depth], cross=x[depth]*y[depth]>0,
                old=np.array([1.55,3.62,0.],np.float32), t=0., beat=0,
                kick=9., clap=9., print_age=9., roll=10., angle=0., start=0.,
                turn=1., count=0, tilt=0., stretch=0., mode=0, step=1.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",42,174),kick=9.,clap=9.,roll=10.,angle=0.,
                 count=0,tilt=0.,stretch=0.,print_age=9.,mode=0,beat=0,pose=(1.66,3.66,0.))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["t"] += b
    t = v["t"]
    if s.drop:
        v["angle"] = 0.
        v["beat"] = e.beats
        v["mode"] = (s.drops-1)%3
        if f.track and f.track.phrase:
            # A cue midway through the record still gets the right figure.
            count = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                        for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.08)
            v["mode"] = max(0,count-1)%3
    n = e.beats-v["beat"]
    mode = v["mode"]
    opening = np.clip((12-s.since)/4,0.,1.)
    drive = max(s.drive,opening)
    if e.kick:
        v["step"] *= -1.
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap or s.drop else v["clap"]+b
    k,l = v["kick"],v["clap"]
    hold = f.pad["pose"].held
    if s.drop or f.pad["cartwheel"].pressed or (e.beat and n%32==16 and drive>.68 and not hold):
        v.update(start=v["angle"],roll=0.,turn=(-1 if (mode==1) ^ bool(n//16%2) else 1))
    if v["roll"]<1. and not hold:
        v["roll"] = min(1.,v["roll"]+b*f.knob["tumble"]/(4 if mode==1 else 8))
        r = v["roll"]
        v["angle"] = (v["start"]+8*v["turn"]*r*r*(3-2*r))%8
    # Loud low notes cast the previous pose in blue before twisting free.
    v["print_age"] += b
    if (h.note and s.since>1.5) or s.drop:
        v["count"] += 1
        v["print_age"] = 0.
        v["old"][:] = (1.87,3.75,0.) if s.drop else v.get("pose",(1.66,3.66,0.))
    thrust = np.exp(-v["print_age"]/.54)
    aim = (1 if v["count"]%2 else -1)*(.17+.38*h.pitch)*h.level
    v["tilt"] += (aim-v["tilt"])*(1-np.exp(-b/.16))
    v["stretch"] += (e.rumble-v["stretch"])*(1-np.exp(-b/.18))
    reach = f.knob["reach"]
    breath = np.sin(t*np.pi/6)
    # Palms flick up on a crack. Feet stamp wide on the sub and gather back in.
    hand = 1.96 - reach*(.72*np.exp(-l/.56)+.24*v["stretch"]) + .13*breath
    foot = 3.73 - reach*(.61*np.exp(-k/.6)+.36*v["stretch"])
    rock = .12*breath + v["tilt"]*drive
    if n//8%2:
        rock += .25*v["step"]*e.thump
    if s.since<1.5:
        spread = 1.-s.since/1.5
        hand += (1.04-hand)*spread
        foot += (2.96-foot)*spread
        rock *= 1-spread
    if hold:
        hand,foot,rock = 1.65,3.62,0.
    v["pose"] = hand,foot,rock
    a = v["a"]
    # Fold left and right together only after turning about the navel.
    angle = v["angle"]
    aa = a - np.float32(angle+rock)
    u = abs(aa-8*np.rint(aa/8))
    ah,af,ar = v["old"]
    if mode==1 and s.drops:
        ar -= angle
    elif mode==2 and n//8%2:
        ah,af,ar = 1.94,3.70,.08*breath
    elif drive<.45 or s.togo<8:
        ah,af,ar = 1.78,3.63,0.
    shadow = a-np.float32(ar)
    w = abs(shadow-8*np.rint(shadow/8))
    ghost = np.minimum(abs(w-ah),abs(w-af))
    palm,heel = abs(u-hand),abs(u-foot)
    edge = np.minimum(palm,heel)
    face = np.where(v["rear"],.04+v["etch"]*(.16+.15*drive),1.).astype(np.float32)
    size = .142+.068*drive+.05*opening
    skin = np.clip((size-edge)*30,0,1)
    ink = np.clip((size+.012-ghost)*25,0,1)*(edge>size+.087)
    # One head and four limbs in repose. Arms stretch away from the head
    # leaving a wedge of darkness between forearm and fingertip.
    head = (u<.13+.07*h.level)
    bone = ((palm<.09+.07*e.crack)|(heel<.07+.08*e.thump))
    rib = v["lace"] & (abs(w-2)<1.38) & (ghost>.28)
    mark = np.maximum(v["ticks"]*(.28+.39*e.air),rib*(.27+.26*drive))
    blue = np.maximum(mark,ink*(.60+.23*drive+.25*thrust))
    cobalt = c["rule"]*(blue*face)[:,None]
    cobalt += c["chalk"]*((ghost<.066)*ink*face*(.44+.23*opening))[:,None]
    live = (.44+.42*drive+.16*opening+.19*thrust)*face
    # The rigid blue figure gets the stage to itself for the first few breaths.
    live *= min(1.,.16+t/24) if not s.drops else 1.
    cobalt += c["pulse"]*(skin*live)[:,None]
    cobalt += c["flesh"]*(head*face*(.48+.48*h.level))[:,None]
    cobalt += c["bone"]*(bone*live*(.22+.30*thrust+.12*opening))[:,None]
    rgb[v["face"]] = cobalt

    # Perspective graduations. Snare and kick knock opposite pairs of
    # measuring rods back through the frame. Hats pick out their cuts.
    z = v["z"]
    right = v["cross"] ^ bool(n//8%2)
    age = np.where(right,k,l).astype(np.float32)
    rod = np.clip((.245-abs(z-.72+age*1.78))*15,0,1)*drive
    ticks = abs(z*4-np.rint(z*4))<.10
    rgb[v["depth"]] = (c["rule"]*(rod+.33*ticks*e.air)[:,None]
                      +c["flesh"]*(rod*right*(.4+.51*e.thump))[:,None])
    rgb *= s.light*(.21+.79*np.clip(s.togo/8,0,1))*(1+.28*opening)*min(1.,.42+f.energy*3)
