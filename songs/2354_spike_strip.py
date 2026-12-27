"""Speed Trap. A magenta tail light burns ever longer tracks on the floor.
The green stinger snaps across just behind it every time. On the drop the
teeth finally bite, the car spits white filings out of the front wheels and
lurches forward on square rims to the bass. Second bust sends the wreck
straight up the wall and two rims pinwheel around the crowd-facing frame."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "SPEED TRAP", "artist": "JOYRYDE", "bpm": 128.0, "seconds": 229}
SWATCHES = {"tail": "#ff006b", "rubber": "#a40039", "spike": "#a1ff09",
            "rim": "#fff9ed", "flare": "#ff7fbc"}
KNOBS = {"skid": Knob(1., .35, 1.6), "teeth": Knob(1., .5, 1.7)}
PADS = {"puncture": Pad("fire", "rim"), "wheelie": Pad("toggle", "tail")}


def course(x,y):
    # One unit per edge, zero at bottom left or front left.
    r = np.maximum(abs(x),abs(y))
    a,b = x/r,y/r
    return .5*np.where(abs(x)>abs(y), np.where(x>0,3+b,7-b),
                       np.where(y>0,5-a,1+a))


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    road = np.flatnonzero((y<-.76)&~cube.posts)
    face = np.flatnonzero((z>.76)&(cube.corners | cube.posts | (abs(x)<abs(z))))
    post = np.flatnonzero(cube.posts)
    top = np.flatnonzero((y>.8)&cube.rails)
    # One distance field for each front wheel, along the three steel
    # members the fragments can hit. Lane offsets keep a coherent spray.
    fans = []
    for side in (-1,1):
        d = np.sqrt((x-side)**2+(y+1)**2+(z-1)**2)
        i = np.flatnonzero(d<2.3)
        fans.append((i,d[i],(.62+.66*g.lane[i]).astype(np.float32),g.grain[i]))
    return dict(score=Score(),motor=Hero("bass",52,223),x=x,y=y,z=z,post=post,
                road=(road,course(x[road],-z[road])), face=(face,course(x[face],y[face])),
                roof=top, across=np.where(abs(x)<abs(z),x,z), fans=fans,
                tread=(g.lane>.48), outer=(abs(cube.xyz)>1.24).sum(axis=1)>=2,
                pos=.09, shift=0., torque=0., step=0, start=0, wreck=99.,
                take=0, kick=9., clap=9., growl=9., throw=9., side=1, debris=[], low=0.)


def paint(rgb,i,c,a):
    j = np.flatnonzero(a>.01)
    if j.size:
        idx, strength = i[j], a[j].astype(np.float32)
        for k in range(3):
            rgb[idx,k] += c[k]*strength


def skid(rgb,route,c,head,length,power,reverse,broken):
    i,u = route
    d = (head-(1-u if reverse else u))%4
    tail = np.clip(1-d/length,0,1)
    marks = (d*9)%1<.62 if broken else 1.
    paint(rgb,i,c["rubber"], (d<length)*marks*power*.69)
    paint(rgb,i,c["tail"], tail*power)
    # A dark pocket ahead of the head and a short brake light behind.
    rgb[i[((d>.145)&(d<.229))|(d>3.94)]] *= .08
    paint(rgb,i,c["rim"] if broken else c["flare"], (d<.145)*power)
    paint(rgb,i,c["tail"], ((d>.229)&(d<.32))*power)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(pos=.09, shift=0., torque=0., step=0, start=0, wreck=99.,
                 take=0, kick=9., clap=9., growl=9., throw=9., debris=[], low=0.,
                 motor=Hero("bass",52,223))
    h = v["motor"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["wreck"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["growl"] += b
    v["throw"] += b
    v["low"] += (max(h.level,e.rumble)-v["low"])*(1-np.exp(-b/.11))
    if s.drop or f.pad["puncture"].pressed:
        v.update(wreck=0., pos=.52, start=e.beats, shift=0., take=v["take"]+1,
                 throw=.29, debris=[[0.,0],[0.,1]])
        if s.drop and f.track and f.track.phrase:
            v["take"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.45*s.span)
    n,age,low = e.beats-v["start"],v["wreck"],v["low"]
    crash = min(1.,max(0.,(12-age)/4))
    go = max(s.drive,crash)
    broken = bool(crash or (s.storm>.51 and v["take"]))
    second = v["take"]>=2
    scene = (s.scene+int(second))%3
    wall = f.pad["wheelie"].active ^ (broken and (second or scene==2))
    build = max(0.,min(1.,s.togo/8))
    # Sample the growl at each attack and when it opens into a new vowel.
    # Each pushes the axle by a quarter turn. It sticks between pushes.
    bark = h.note or (h.on and abs(h.pitch-v["torque"])>.13 and v["growl"]>.27)
    if bark:
        v.update(torque=h.pitch, growl=0., step=v["step"]+1)
    if broken and (bark or e.kick):
        v["shift"] += .19+.29*v["torque"]+.11*e.kick
    if e.snap:
        v["side"] *= -1
    before = v["pos"]
    if broken:
        jump = v["shift"]*(1-np.exp(-b/.078))
        v["shift"] -= jump
        v["pos"] += jump+.074*b
    else:
        v["pos"] += b*(.22+.43*go+.21*low+.23*e.lift)
        # Just too late, with the leading edge of the trap at its heels.
        if (before-.79)//4 != (v["pos"]-.79)//4:
            v["throw"] = 0.
        if e.snap and v["throw"]>1.15:
            v["throw"] = 0.
    pos = v["pos"]
    if broken and (e.snap or bark) and age>.35 and (not v["debris"] or v["debris"][-1][0]>.37):
        v["debris"] = v["debris"][-2:]+[[0.,int((v["side"]>0) ^ (n//8%2==1))]]

    # Rubber treads on two front tyres flatten on impact. Each change of
    # engine pitch bites a lime notch out of a different lug on both tyres.
    i = v["post"]
    x,z = v["x"][i],v["z"][i]
    u = .5+.5*v["y"][i]
    front = z>0
    squeeze = min(1.,v["kick"]*2.3)
    height = .24+.46*low+.18*squeeze
    spin = u*(4 if scene!=2 else 6)/height+(pos if n//8%2 else -pos)*np.sign(x)
    teeth = abs(spin-np.rint(spin))
    grip = (u<height)&(teeth<.31)&front
    paint(rgb,i,c["tail"], grip*(.27+.56*go+.15*low))
    rim = abs(u-(.12+.73*squeeze))
    paint(rgb,i,c["flare"], (rim<.11)*go*front*max(0.,1-v["kick"]*1.48))
    note = .2+.61*v["torque"]
    if v["step"]%2:
        note = np.where(x>0,1-note,note)
    valve = abs(u-note)<.088+.04*low
    rgb[i] *= (1-.91*valve*front)[:,None]
    paint(rgb,i,c["spike"],valve*front*(.24+.47*low+.4*np.exp(-v["growl"]/.26)))
    paint(rgb,i,c["rubber"],(~front)*v["outer"][i]*(teeth<.21)*(u<height)*go)

    # Clap throws the spikes across the roof. Their black triangular gaps
    # fall at different widths on the inner and outer strips. Hat tips glint.
    i = v["roof"]
    d = v["across"][i]*v["side"]
    phase = (d*4*f.knob["teeth"]+.19*v["tread"][i])%1
    saw = phase<np.where(v["outer"][i],.68,.34)
    reach = min(1.,v["clap"]*3.4)
    blade = (d<2*reach-.95)&(d>2*reach-2.18)&saw
    depth = np.where(v["z"][i]>.76,1.,.31)
    paint(rgb,i,c["spike"],blade*depth*go*max(0.,1-.92*v["clap"]))
    paint(rgb,i,c["flare"],(phase<.115)*depth*min(1.,2*e.air)*go)
    if crash:
        paint(rgb,i,c["tail"],(~saw)*crash*depth*.86)
    rgb *= s.light*(.18+.82*build)
    # Spin out of the road plane and up the front of the rig.
    length = (.66+.24*(int(pos/4)%5)+.31*low)*f.knob["skid"]
    skid(rgb,v["face"] if wall else v["road"],c,pos,length,
         (.75+.25*go)*s.hero_light,False,broken)
    if broken and (second or n//16%2):
        skid(rgb,v["road"] if wall else v["face"],c,pos,.72*length,.76*s.light,True,True)
    elif not wall and 1.<pos%4<4.:
        # The windscreen mirror catches the tail on the back straight.
        # Bank the reflection round the top corners on entry and exit.
        i,u = v["face"]
        distance = 1.76+.5*(pos%4-1)-u
        mirror = min(1.,(pos%4-1)*3,(4-pos%4)*3)*s.hero_light
        paint(rgb,i,c["tail"],np.clip(1-abs(distance+.14)/.41,0,1)*mirror)
        paint(rgb,i,c["flare"],(abs(distance)<.073)*mirror)
    # Trap on the front straight. Cut teeth OUT of the skid and leave
    # just the sharp leading edge of each one fluorescent green.
    i,u = v["face"]
    a = v["throw"]
    if a<1.15 or crash:
        progress = 1. if crash else min(1.,a*3.5, (1.15-a)*2)
        strip = u<progress
        tooth = (u*9*f.knob["teeth"]+.14*v["tread"][i])%1
        black = tooth<np.where(v["outer"][i],.52,.32)
        rgb[i[strip & black]] *= .02
        paint(rgb,i,c["spike"],strip*(tooth>.64)*s.light*(.76+.24*crash))

    # Filings bounce in a parabola. Strips carry different launch speeds,
    # so the fan opens out before it cools to pink and falls through the floor.
    for one in v["debris"]:
        a,side = one
        i,d,pace,grain = v["fans"][side]
        flight = (3.4*a-1.74*a*a)*pace
        gap = flight-d
        shower = (gap>-.14)&(gap<.49)&(grain>.29)
        fade = min(1.,max(0.,1.7-a))*s.light
        hot = (abs(gap)<.14)&(grain>.43)
        j = np.flatnonzero(shower | hot)
        idx = i[j]
        red = shower[j].astype(np.float32)*fade
        white = hot[j].astype(np.float32)*fade
        for k in range(3):
            rgb[idx,k] += red*c["tail"][k]+white*c["rim"][k]
        one[0] += b
    v["debris"] = [one for one in v["debris"] if one[0]<1.7]
    rgb *= min(1.,.21+3*f.energy)
