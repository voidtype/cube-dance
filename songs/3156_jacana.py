"""Shelter. A chestnut wing opens round the front roof. Four caramel chicks
answer the singer from a lily pad, then scramble under it, the last one late.
The wing shuts and lifts at the drop. Eight spindly gold legs stick out,
stepping in pairs through the rain. Next time the two wings scull in opposite
directions and the feet pedal double time over their broken reflections."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shelter", "artist": "SpectraSoul, Lily McKenzie", "bpm": 165.0, "seconds": 235}
SWATCHES = {"wing": "#e44514", "quill": "#ff9550", "feet": "#ffc110",
            "down": "#fff1a3", "leaf": "#00a758", "rain": "#91cced"}
KNOBS = {"stride": Knob(1, .2, 1.5), "wingspan": Knob(1, .6, 1.35)}
PADS = {"flap": Pad("fire", "quill"), "huddle": Pad("hold", "feet")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).T
    # Signed distance around the roof and the water from the front centre.
    u = np.where(abs(x) <= abs(z), np.where(z>0, x, np.sign(x)*(4-abs(x))),
                 np.sign(x)*(2-z)).astype(np.float32)
    p = np.flatnonzero(cube.posts)
    # Two distinct rows face out on each post. Keep the third for falling water.
    outer = abs(z[p]) > .91
    side = np.sign(x[p])
    toe = np.where(abs(x[p])>.91, 1., -1.).astype(np.float32)
    return dict(hero=Hero("voice", 300, 990), score=Score(), u=u,
                top=np.flatnonzero(~cube.posts & (y>0)), pond=np.flatnonzero(~cube.posts & (y<0)),
                p=p, x=x, y=y, z=z, toe=toe, side=side, outer=outer,
                wet=(.72*side+.23*toe+.44*np.sign(z[p])).astype(np.float32),
                 t=0., swing=0., kick=9., slap=9., flap=9.,
                bird=0, call=np.zeros(4,np.float32), step=1., tucked=0., wind=0.)


def render(f, rgb):
    v,c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,990),kick=9.,slap=9.,flap=9.,tucked=0.,wind=0.)
        v["call"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["t"] += b
    t = v["t"]
    if e.kick:
        v["step"] *= -1
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["flap"] = 0. if f.pad["flap"].pressed or s.drop else v["flap"]+b
    v["call"] *= np.exp(-b/.73)
    if h.note:
        v["bird"] = (v["bird"]+1+int(h.pitch>.6))%4
        v["call"][v["bird"]] = 1.
    if s.drop:
        v.update(swing=0., tucked=1.)
    fly = max(0.,min(1.,(11-s.since)/3))
    go = max(s.drive, fly)
    double = s.drops>0 and s.drops%2==0
    carry = (s.drops and s.storm>.58 and s.calm<5) or f.pad["huddle"].held
    v["tucked"] += (float(carry)-v["tucked"])*(1-np.exp(-b/.9))
    tuck = v["tucked"]
    v["swing"] += b*(.38+.62*go)*(1.65 if double else 1.)
    phase = v["swing"]*np.pi/2
    beat = e.beats
    act = (s.scene+s.drops)%4
    v["wind"] += b*(.32+.6*go+.4*e.air)
    k, snap = v["kick"], v["slap"]
    flap = max(np.exp(-v["flap"]/1.4), .55*e.crack)
    lean = (.25+.46*go)*np.sin(phase*(.5 if act in (0,2) else 1.))
    if tuck<.5:
        lean += .47*np.cos(t*.18)
    # The wing hinges at the shoulder. The outer primaries lift one after
    # another on each syllable. A snare sends beads out along the quills.
    i = v["top"]
    u = v["u"][i]
    radius = abs(u-lean) if not double else abs(abs(u)-.66-.43*np.sin(phase)*np.sign(u))
    span = (.78+.25*go+.62*flap+.30*fly)*f.knob["wingspan"]
    feather = radius*(3.3 if beat//16%2 else 2.6) + .26*v["y"][i] + .22*np.sin(phase)
    barb = feather-np.floor(feather)
    index = np.floor(feather).astype(int)%4
    call = v["call"][index]
    cover = (radius<span+.34*call)*(barb<.68+.14*fly)
    roof = c["wing"]*(cover*(.57+.32*go+.14*fly))[:,None]
    roof += c["quill"]*(cover*(barb<.21)*(.6+.32*h.level))[:,None]
    spray = np.clip(1.3-abs(radius-2.8*snap)*4,0,1)*max(0.,1.-snap/1.4)
    roof += c["rain"]*(spray*(.38+.65*go))[:,None]
    roof += c["down"]*(cover*call)[:,None]

    rgb[i] = roof

    # Four lily pads at the waterline. Each bass note unfurls a leaf.
    # Footfalls throw an expanding ring across the water from one toe.
    i = v["pond"]
    u = v["u"][i]
    near = abs(abs(u)-1.)
    shore = np.where(abs(u)<1.86,1.,.42*go).astype(np.float32)
    vein = np.cos(16*u+2*np.sin(t*.84)+v["y"][i]*5)
    leaf = (abs(near-.19)<.14+.33*e.rumble)*(.60+.42*e.rumble)*(vein>-.52)
    pond = c["leaf"]*(leaf*shore)[:,None]
    dist = abs(u-v["step"]) if beat//8%2 and not fly else near
    ring = np.clip(1.5-abs(dist-1.65*k)*5,0,1)*max(0.,1-k/1.3)
    pond += c["rain"]*(ring*shore*(.31+.62*go))[:,None]
    if double and tuck>.1:
        ripple = np.sin(12*u+phase*2+v["y"][i]*7)>.33
        pond += c["feet"]*(ripple*(near<.53)*shore*.54*tuck)[:,None]

    p = v["p"]
    y,side,toe = v["y"][p], v["side"], v["toe"]
    back = v["z"][p]<0
    weight = np.where(back,.34+.32*fly,1.).astype(np.float32)
    streak = (y+v["wind"]*(1+.08*toe)+v["wet"])%1.04
    rain = (streak < .083+.077*e.air)*(.30+.54*e.air+.23*go)
    legs = c["rain"]*(rain*weight*(~v["outer"] | (tuck<.3)))[:,None]
    shoulder = .44-.33*side*lean-.18*h.level+.21*flap
    rib = (y>shoulder)&(~back | (tuck>.42))
    legs += c["wing"]*(rib*weight*(.63+.27*go))[:,None]
    # Eight toes, two on each upright. Bunch together, hang down, kick out.
    if tuck>.025:
        lift = .41*max(0.,1-s.since/1.65)**2
        gait = np.sin(phase+back*1.3+toe*1.45+side*(1.55 if act!=2 else .35))
        ankle = -.13-lift+.21*toe+.37*gait*f.knob["stride"]-.26*e.thump*side*v["step"]
        ankle = np.clip(ankle,-.70,.31)
        call = v["call"][((side>0)*2+(toe>0).astype(int))]
        leg = (y>ankle)&(y<shoulder+.06)&v["outer"]
        legs += c["feet"]*(leg*weight*tuck*(.64+.25*fly))[:,None]
        tip = (abs(y-ankle)<.095+.14*call)&v["outer"]
        legs += c["down"]*(tip*tuck*weight*(.88+.6*call))[:,None]
    # The straggler waits while the others run in. Its last hop is a long one.
    if tuck<.99:
        for j in range(4):
            call = v["call"][j]
            run = np.clip(((34,24,15,5)[j]-s.togo)/4,0.,1.)
            sign = -1 if j<2 else 1
            home = .21+.39*(j in (0,3))+.083*np.sin(t*(.9+.13*j)+j)
            pos = home+(1-home)*min(1.,run*2)
            chick = (abs(u-sign*pos)<.105+.048*call)*(run<.57)
            warm = c["feet"]+.68*call*c["down"]
            pond += warm*(chick*(1-tuck)*(.85+.35*call))[:,None]
            if run>.45:
                climb = abs(y-(-.82+2.5*(run-.45)))<.14
                legs += warm*((side==sign)*climb*(~back)*(1-tuck)*(run<1))[:,None]
    rgb[i] = pond
    rgb[p] = legs
    rgb *= (.22+.78*min(1.,f.energy*3))*s.light*(.27+.73*np.clip(s.togo/8,0,1))*(1+.24*fly)
