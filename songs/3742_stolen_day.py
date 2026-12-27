"""Raven steals daylight. A black wedge pecks the amber slit of a cedar
chest. Its lid peels off and a smaller, hotter box stares out. In the quiet
all we see is the leak, the eye and the tips of the wings. The last box bursts
open on the drop. A ball of daylight is carried up one post, scorching the
flight feathers and leaving bright chips stuck to the rafters. Next time the
reflection climbs the other post too and the two halves meet at the smoke hole."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Raven - Original Mix", "artist": "Proxy", "bpm": 128.0, "seconds": 322}
SWATCHES = {"cedar": "#d6260a", "leak": "#ff810e", "quill": "#6917ff",
            "ash": "#c18aff", "day": "#fff5c7"}
KNOBS = {"wingspan": Knob(1.,.52,1.46), "sun": Knob(1.,.66,1.37)}
PADS = {"steal": Pad("fire","day"), "peck": Pad("fire","leak")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    across = np.where(abs(z)>abs(x),x,z)
    outer = (abs(x)+abs(y)+abs(z))
    rib = np.empty(cube.n,np.float32)
    for run in cube.runs:
        rib[run] = cube.rng.random()
    # Stagger the ends of the primary feathers. Cut the painted eye and
    # the wood on different strips so the lid can come off in one piece.
    roof = np.flatnonzero(y>.76)
    chip = np.floor((x[roof]+1.5*z[roof]+2.6)*6).astype(int)
    return dict(hero=Hero("lead",312,550),score=Score(),x=x,y=y,z=z,
                across=across, rib=rib, outer=outer, diag=cube.diagonals,
                face=np.flatnonzero(z>.75), posts=np.flatnonzero(cube.posts),
                floor=np.flatnonzero(y<-.76), roof=roof, chips=chip,
                flecks=np.zeros(36,np.float32), grain=cube.rng.random(len(roof)),
                back=np.flatnonzero((z<-.77)&(y>0)), strike=9., flap=9.,
                peck=9., target=-.4, beak=-.4, side=-1, low=0., air=99.,
                second=False, start=0, t=0., cut=9., perch=0, feather=0.)


def put(rgb,i,colour,amount):
    j = np.flatnonzero(amount>.007)
    if j.size:
        k,v = i[j],amount[j].astype(np.float32)
        for ch in range(3):
            rgb[k,ch] += v*colour[ch]


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a["flecks"].fill(0)
        a.update(hero=Hero("lead",312,550),strike=9.,flap=9.,peck=9.,target=-.4,
                 beak=-.4,side=-1,low=0.,air=99.,second=False,start=0,t=0.,
                 cut=9.,perch=0,feather=0.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        a.update(second=s.drops>=2,start=e.beats,perch=0)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            a["second"] = sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                       for j,p in enumerate(ps) if p.time<=(f.track.elapsed or 0)+.15*s.span)>=2
    a["air"] = 0. if s.drop or f.pad["steal"].pressed else a["air"]+b
    a["strike"] = 0. if e.kick or s.drop else a["strike"]+b
    a["flap"] = 0. if e.snap else a["flap"]+b
    a["low"] += (e.rumble-a["low"])*(1-np.exp(-b/.16))
    a["t"] += b
    t,age,bass = a["t"],a["air"],a["low"]
    n = e.beats-a["start"]
    twin = a["second"]
    act = (s.scene+int(twin))%3
    rise = max(0.,min(1.,(11-age)/2))
    flight = max(rise,min(1.,max(0.,(s.storm-.46)*2.3)) if s.drops and s.calm<5 else 0.)
    go = max(s.drive,rise)
    a["peck"] += b
    if h.note or f.pad["peck"].pressed:
        a["side"] *= -1
        a.update(target=a["side"]*(.16+.55*h.pitch),peck=0.)
        if flight>.45:
            a["flecks"][int((a["target"]+2.6+1.38)*6)] = 1.
    a["beak"] += (a["target"]-a["beak"])*(1-np.exp(-b/.093))
    beak = a["beak"]
    bite = max(np.exp(-a["peck"]/.49),.77*h.level)
    slam = max(0.,1-a["strike"]*1.38)
    clap = max(0.,1-a["flap"]*1.23)
    # A lid lifts from one hinge, travels overhead, then strikes the
    # far wall. The side of the next hinge depends on the rasping lead.
    a["cut"] += b
    if (e.snap or h.note) and a["cut"]>5.8 and flight<.4:
        a["cut"],a["perch"] = 0.,a["perch"]+1
    layer = min(2,int(e.lift*3)) if e.lift else a["perch"]%3
    hinge = 1 if a["perch"]%2 else -1
    lid = a["cut"]
    if flight<.96:
        i = a["face"]
        x,y,z = a["x"][i],a["y"][i],a["z"][i]
        level = 1-flight
        # Shrink the box onto the inside rails. When the drums thin
        # out it hangs from a single amber seam and one painted eye.
        high = y>.76
        upright = (abs(y)<=.76)
        rim = a["outer"][i]-np.minimum(abs(x),abs(y))
        rod = (rim>1.84 if layer==0 else rim<1.82 if layer==1 else rim>1.73)
        draw = np.clip((1.2+hinge*x-2.6*min(lid,1.))*12,0,1)
        seam = high & (abs(x)<1-.16*layer)
        leak = c["leak"]*(1-.36*layer)+c["day"]*(.36*layer)
        put(rgb,i,leak,seam*(rod| (a["rib"][i]>.64))*(1-.73*draw)*(.52+.28*bite)*level)
        wood = upright & (y<.48-.17*layer) & (y>-.78+.27*slam)
        notch = abs(y+.13*hinge*x-.27*np.sin(t*.68))>.13+.15*bass
        put(rgb,i,c["cedar"],wood*notch*(rod|(go>.56))*(.43+.32*bass)*level)
        eye = abs(y-.29+.18*np.sin(.8*t))+.08*a["rib"][i]
        stared = upright & (x*hinge>0) & (eye<.33) & (eye>.074+.09*clap)
        put(rgb,i,leak,stared*(.55+.44*bite)*level)
        put(rgb,i,c["cedar"],(a["diag"][i] & (y<0))*level*(.29+.54*go))
        if lid<1.5:
            i = a["roof"]
            travel = .82*a["z"][i]+.51*hinge*a["x"][i]
            curl = abs(travel-1.26+lid*1.79)
            put(rgb,i,leak,(curl<.32)*(.31+.42*go)*level)
        i = a["back"]
        put(rgb,i,c["cedar"],(abs(a["x"][i]+hinge*.65)<.51)*max(0.,1-abs(lid-1.3)*2)*level)
    # The talons close with the kick. Between them a scarlet floor of
    # cedar splinters, then only charred violet stubs remain.
    i = a["floor"]
    q = a["across"][i]
    near = np.where(a["z"][i]>.72,1.,.085)
    foot = abs(abs(q)-.23-.48*(1-slam))
    nails = (foot<.17+.14*bass)&(foot>.043)
    put(rgb,i,c["leak"] if flight<.5 else c["ash"],nails*(.4+.55*slam)*near)
    board = (abs(q)<.27+.31*bass)&(a["rib"][i]<.67)
    put(rgb,i,c["cedar"] if flight<.5 else c["quill"],board*(.36+.48*go)*near)
    # Each clap sweeps one wing down. Bass opens the fan of primaries,
    # exposing a deeper purple second rank when the bird takes off.
    i = a["posts"]
    x,y,z,r = a["x"][i],a["y"][i],a["z"][i],a["rib"][i]
    a["feather"] += b*(.23+.42*go)
    tilt = np.sin(a["feather"]*np.pi+x*(1.55 if act==1 else .33))
    sweep = .41*tilt+.33*clap*np.sign(x)*a["side"]
    fan = (.21+.25*bass+.14*flight)*f.knob["wingspan"]
    u = y-sweep+.49*(r-.5)
    tips = np.clip((fan-abs(u))*11,0,1)
    strength = (.21+.47*go+.18*flight)*np.where(z>0,1.,.08+.20*flight*(r>.62))
    put(rgb,i,c["quill"],tips*strength)
    put(rgb,i,c["ash"],(abs(u+fan)<.098)*clap*strength)
    if flight>.01:
        # It seizes the sun in a lower corner. Follow a hooked path
        # up the post and over the lintel, then dive for another catch.
        cycle = age if age<9 else (age-9)%(8 if act!=2 else 4)
        if age>=9 and act==2:
            cycle *= 2
        side = -1 if age<9 or n//8%2 else 1
        lift = min(1.,cycle/3.15)
        fly = max(0.,min(1.,(cycle-3.15)/3.35))
        cy = -.88+1.78*lift*lift*(3-2*lift)
        cx = side*(.93-(.93 if twin else 1.86)*fly)
        if cycle>6.5:
            cy -= min(1.,(cycle-6.5)/1.5)**2*1.78
            if twin:
                cx = -.93*min(1.,(cycle-6.5)/1.5)
        i = a["face"]
        x,y = a["x"][i],a["y"][i]
        dx = abs(x)-abs(cx) if twin else x-cx
        d = np.hypot(dx,y-cy)
        radius = (.53+.19*rise+.14*bass+.13*slam)*f.knob["sun"]
        flame = np.clip((radius-d)*9,0,1)
        put(rgb,i,c["leak"],flame*flight)
        put(rgb,i,c["day"],np.clip((radius*.73-d)*12,0,1)*flight)
        put(rgb,i,c["cedar"],(abs(radius-d)<.12)*flight)
        # Chips sticking to the roof persist across flights.
        if cy>.68:
            a["flecks"][int((cx+3.98)*6)] = 1.
        i = a["roof"]
        chip = a["flecks"][a["chips"]]
        put(rgb,i,c["day"],chip*(a["grain"]>.58)*(a["z"][i]>-.25)*(.44+.22*e.air))
        put(rgb,i,c["quill"],(a["z"][i]<.74)*(a["rib"][i]>.5)*(abs(a["across"][i]-beak)<.33)*flight)
    a["flecks"] *= np.exp(-b/21)
    # Negative silhouette of the bill, with two thin singed edges.
    # It bites a different side of the captive sun on every attack.
    i = a["face"]
    if flight>.5:
        # At a corner cut diagonally across both limbs of the frame.
        # Keep the centre incandescent when the jaws snap shut.
        bend = min(1.,max(0.,(abs(cy)-.45)*2.3))
        run = abs(dx) if abs(cx)>.69 else dx
        edge = (1-bend)*(y-cy)+bend*run
        gap = abs(edge-a["side"]*(.22+.21*(1-bite)))
        if bend>.6 and abs(cx)>.69:
            gap = abs(d-.29-.19*(1-bite))
        mask = (d<radius+.06)&(d>.23)
    else:
        gap = abs(a["x"][i]-beak)
        mask = a["y"][i]>.76
    jaw = .057+.118*bite+.073*a["rib"][i]
    rgb[i[mask & (gap<jaw)]] *= .012
    put(rgb,i,c["day"],mask*(abs(gap-jaw-.058)<.059)*(.41+.63*bite)*s.hero_light)
    rgb *= (.17+.83*min(1.,3.5*f.energy))*s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
