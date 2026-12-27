"""Three seals trace an eccentric orbit around a rotary engine. Petrol enters
one pocket, plum compresses in the next, tangerine exhaust escapes from the
last. Each lead note picks out a moving seal in silver. The engine coasts,
then a second rotor engages half a turn behind on a white shaft. It counter-
rotates on the second drop and both rotors mesh into six teeth on the third."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rotary Motion", "artist": "Technicolour, LSB, Komatic", "bpm": 174.0, "seconds": 445}
SWATCHES = {"intake": "#008aff", "squeeze": "#c22bda", "burn": "#ff650c", "steel": "#e3faff"}
KNOBS = {"rpm": Knob(1,.4,1.65), "eccentric": Knob(1,.12,1.7)}
PADS = {"overrun": Pad("fire","burn"), "clutch": Pad("hold","steel")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    spine = cube.rails & (abs(z)<abs(x))
    faces = []
    for sign in (1,-1):
        i = np.flatnonzero((z*sign>0)&~spine)
        # A turn has length three. Vary the angle slightly across the
        # truss thickness so the leading edges rake across the four strips.
        theta = np.arctan2(y[i]*1.14,x[i])
        radial = np.maximum(abs(x[i]),abs(y[i]))
        arc = theta*(3/TAU)+.31*(radial-.94)
        faces.append((i,arc,np.sin(theta),np.cos(theta),np.cos(2*theta),cube.diagonals[i]))
    i = np.flatnonzero(spine)
    return dict(score=Score(), hero=Hero("lead",345,825), faces=faces,
                axle=(i,z[i],np.arctan2(y[i],x[i])*(3/TAU),x[i]*y[i]>0,y[i]>0),
                turn=0., rpm=.04, kick=9., snap=9., start=0, lap=0, boost=9., spark=9.,
                seal=0, pitch=.5, low=0., clutch=0., port=0, torque=0.)


def apply(rgb,i,tone,power):
    j = np.flatnonzero(power>.01)
    rgb[i[j]] += power[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",345,825),turn=0.,rpm=.04,kick=9.,snap=9.,start=0,lap=0,
                 boost=9.,spark=9.,seal=0,low=0.,clutch=0.,torque=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,lap=s.drops,clutch=1.)
        if f.track and getattr(f.track,"phrases",None):
            v["lap"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.2) or s.drops
    n = e.beats-v["start"]
    reverse,split,gear = n//8%2,n//16%2,n//32%4
    v["boost"] = 0. if s.drop or f.pad["overrun"].pressed else v["boost"]+b
    surge = max(0.,min(1.,(10-v["boost"])/2))
    go = max(surge,s.drive)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["spark"] += b
    if e.snap:
        v["port"] ^= 1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.185 and v["spark"]>.32) or s.drop:
        tooth = int(min(2,max(0,h.pitch*3)))
        if tooth==v["seal"]:
            tooth = (tooth+1+reverse)%3
        v.update(spark=0.,seal=tooth,pitch=h.pitch)
    # Smooth shaft speed, but let each kick advance the eccentric immediately.
    k,a = v["kick"],v["snap"]
    low = v["low"] = v["low"]+(min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.16))
    couple = max(float(f.pad["clutch"].held),surge,.78*s.storm if s.drops else .19*go)
    v["clutch"] += (couple-v["clutch"])*(1-np.exp(-b/1.45))
    clutch = v["clutch"]
    target = .046+go*(.16,.204,.12,.235)[gear]+.056*low+.12*surge+.05*split
    v["rpm"] += (target-v["rpm"])*(1-np.exp(-b/(.36 if surge else 2.1)))
    if e.kick:
        v["torque"] += .135*go
    step = v["torque"]*(1-np.exp(-b/.17))
    v["torque"] -= step
    v["turn"] = (v["turn"]+f.knob["rpm"]*(b*v["rpm"]+step))%3
    turn = v["turn"]
    call = max(np.exp(-v["spark"]/.52),h.level)
    kick = max(0.,1-k/.8)
    snap = max(0.,1-a/.76)
    paint = np.array([c["intake"],c["squeeze"],c["burn"]],np.float32)
    dim = s.light*(.17+.83*min(1.,max(0.,s.togo/8)))
    # The shaft runs through empty air. Its reflections on the other
    # four rails show the twist between the two rotors.
    i,z,theta,diag,up = v["axle"]
    q = theta-turn+z*(.28+.15*split)
    spiral = abs(q-np.rint(q))
    pair = diag==bool(reverse)
    glint = (spiral<.077+.054*surge)*clutch*np.where(pair,1.,.52)
    apply(rgb,i,c["steel"],glint*(.37+.57*surge))
    # Opposing ports. Kick inhales a slug, snare fires a jet back through.
    intake = abs(z-1+1.74*k)
    out = abs(z+.92-2.52*a)
    apply(rgb,i,c["intake"],(intake<.31+.23*low)*(up==bool(split))*(.32+.62*go))
    apply(rgb,i,c["burn"],(out<.39)*(diag==bool(v["port"]))*(.34+.7*go))
    apply(rgb,i,c["squeeze"],(spiral>.39)*low*(.2+.44*go)*pair)
    rgb *= dim
    shaft = TAU*turn
    ex = .125*f.knob["eccentric"]*(.6+.4*go)
    # The offset shaft rotates three times per revolution of the triangle.
    # A pocket shortens as it passes through the waist of the housing.
    for rear,(i,arc,sy,cx,pinch,lace) in enumerate(v["faces"]):
        if rear and clutch<.075:
            continue
        angle = turn
        if rear:
            angle = 1.5+(-turn if v["lap"]==2 else turn)
        wobble = ex*(np.cos(shaft)*sy-.75*np.sin(shaft)*cx)
        u = arc-angle+(wobble if rear else -wobble)
        tooth = np.floor(u+.28).astype(np.int32)
        d = u-tooth
        pocket = tooth%3
        width = .248+.039*pinch*(1-2*split)+.045*surge
        width = width + (pocket==0)*(.21*kick) + (pocket==1)*(.19*low) + (pocket==2)*(.22*snap)
        if rear:
            width *= .76
        if gear==2:
            d = np.where(pocket==1,-d+.18,d)
        pressure = np.clip((width-d)*32,0,1)*np.clip((d-.048)*55,0,1)
        # A black notch opens in the trailing face as the exhaust divides.
        if split:
            pressure *= abs(.19-d)>.035
        power = (.52+.33*go+.24*surge)*dim
        if rear:
            power *= clutch*.79
        pulse = np.where(pocket==0,kick,np.where(pocket==1,low,snap))
        body = pressure*power*(.78+.33*pulse)*np.where(lace,.76,1.)
        j = np.flatnonzero(body>.008)
        rgb[i[j]] += paint[pocket[j]]*body[j,None]
        # Chrome seal and its coloured after-edge. The high point of each
        # new note grips the front rotor until the next note takes over.
        chosen = pocket==v["seal"]
        silver = abs(d+.02)
        seal = np.clip((.034+.026*surge+.092*chosen*call-silver)*55,0,1)
        light = seal*(.21+.14*go+.95*chosen*(.46+.54*call))
        if not rear:
            # A detached silver lip on just the firing chamber.
            lip = chosen & (abs(d+.203)<.032)
            apply(rgb,i,c["steel"],lip*(.42+.58*call)*s.hero_light)
        apply(rgb,i,c["steel"],light*(.52*clutch if rear else 1.)*s.hero_light)
        if v["lap"]>=3 and clutch>.33:
            extra = abs(d-.552)
            apply(rgb,i,c["burn"],(extra<(.041 if rear else .058))*clutch*.86*dim)
        # On a snare the exhaust peels away from the rotor as a separate
        # flame, then fades to leave a very clear gap between the chambers.
        jet = abs(d-.43-.41*a)<.115
        apply(rgb,i,c["burn"],jet*(pocket==2)*snap*power)
    rgb *= min(1.,.24+f.energy*3.4)
