"""Chord Time. Three watches keep different hours. Each piano chord clicks a
hand round to its next notch, echoed on the big jade face over the crowd.
The three wind towards midnight, stand together for a bar, then sweep as a
single blade. Later strikes turn it backwards, split it or spin it in depth.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Chord Time", "artist":"Lynx", "bpm":175.0, "seconds":313}
SWATCHES = {"jade":"#00e788", "brass":"#f49721", "steel":"#91adce", "ivory":"#f4ffe3"}
KNOBS = {"Winder":Knob(1.,.5,1.75), "Blade":Knob(1.,.55,1.6)}
PADS = {"Midnight":Pad("fire","ivory"), "Counter":Pad("toggle","brass")}
METAL = ("jade","brass","steel")
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    faces = []
    # The three clocks share jambs. Give these to the large front clock.
    front = (z>0)&(cube.posts | cube.corners | (abs(x)<abs(z)))
    for mask,u in ((front,x),((x<0)&~front&((abs(x)>abs(z)) | cube.posts),z),
                   ((x>0)&~front&((abs(x)>abs(z)) | cube.posts),-z)):
        i = np.flatnonzero(mask)
        angle = (np.arctan2(u[i],y[i])/TAU).astype(np.float32)
        edge = np.maximum(abs(u[i]),abs(y[i]))
        marks = abs(angle*12-np.rint(angle*12))
        quarter = abs(angle*4-np.rint(angle*4))
        faces.append((i,angle,edge,marks,quarter))
    return dict(hero=Hero("stab",310,1120),score=Score(),faces=faces, x=x,y=y,z=z,
                hand=np.array([.36,.64,.13]), target=np.array([.36,.64,.13]),
                flash=np.zeros(3), next=0, time=0., step=0., start=0, strike=99.,
                clap=9., kick=9., bass=0., chime=0., which=0, wind=0., 
                depth=np.where(z>0,1.,.48).astype(np.float32))


def gap(a):
    return abs(a-np.rint(a))


def add(rgb,i,col,w):
    j = np.flatnonzero(w>.008)
    if j.size:
        rgb[i[j] if i is not None else j] += col*w[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",310,1120), start=0, strike=99., clap=9.,
                 kick=9., chime=0., time=0., wind=0., step=0.,  next=0)
        v["flash"].fill(0.)
        v["hand"][:] = v["target"][:] = (.36,.64,.13)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop or f.pad["Midnight"].pressed:
        v.update(start=e.beats, strike=0., step=0., which=max(0,s.drops-1), wind=0.)
        v["hand"].fill(0.)
        v["target"].fill(0.)
        v["flash"].fill(1.)
    v["time"] += dt
    v["strike"] += dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.14))
    t,r,k,clap,bass = v["time"],v["strike"],v["kick"],v["clap"],v["bass"]
    n = e.beats-v["start"]
    turn = n//8%2
    half = n//16%2
    act = (v["which"]+s.scene)%4
    strike = min(1.,max(0.,(10-r)/2))
    go = max(s.drive,strike)
    together = r<10 or (s.storm>.62 and go>.42)
    direction = -1 if f.pad["Counter"].active ^ (act==1) else 1
    v["flash"] *= np.exp(-dt/.52)
    v["chime"] *= np.exp(-dt/.38)
    # The hands count different subdivisions until a chord corrects one.
    if h.note:
        j = (v["next"]+(1 if turn else -1))%3
        v.update(next=j,chime=1.)
        v["flash"][j] = 1.
        if not together:
            other = v["target"][(j+1)%3]
            ahead = (other-v["target"][j])%1
            v["target"][j] += max(1,round(ahead*5))/12
    near = 1-min(1.,max(0.,s.togo/32))
    if together:
        # One bar of twelve o'clock. The first beat after it releases
        # the blade, then each eight beats changes its gearing.
        if r>4:
            v["step"] += dt*direction*(.125 if not turn else .25)*f.knob["Winder"]
        v["hand"].fill(v["step"])
        v["target"][:] = v["hand"]
    else:
        v["target"] += dt*f.knob["Winder"]*np.array([1/16,1/27,1/41])*(1-near)
        if e.beat and near>0:
            v["target"] += (np.ceil(v["target"])-v["target"])*near**2*.48
        v["hand"] += (v["target"]-v["hand"])*(1-np.exp(-dt/.11))
    v["wind"] += dt*(.56+.91*bass)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-abs(phase-.5)*4)*min(1.,e.air*3)
    shine = max(v["chime"],h.level*.68)
    for j,(i,u,edge,marks,quarter) in enumerate(v["faces"]):
        face = c[METAL[j]]
        small = j!=0
        a = v["hand"][j]
        power = .54 if small else 1.
        # Twelve incised hour marks. The quarter markers fly apart on
        # a snare while the escapement bites into the intervening teeth.
        outer = edge>.92
        tick = (marks<.067+.040*go)&(outer | (quarter<.028))
        rim = gap(u-a+.091)<.085
        if not small:
            add(rgb,i,face,tick*power*(.38+.28*go+.26*hat))
            add(rgb,i,face,rim*(~outer)*power*(.3+.35*bass))
        fork = abs(quarter-min(.58,clap*.66))
        if not small:
            add(rgb,i,c["steel"],(fork<.068)*outer*power*max(0.,1-clap*1.23)*(.47+.53*go))
        # Kick sets the counterweight swinging. The low end winds a
        # concentric spring out behind it, longer on the heavy phrases.
        bob = a+.5+.078*np.sin(v["wind"]*2.3)*(.45+bass)
        g = gap(u-bob)
        weight = (g<.034+.045*max(0.,1-k*1.7)) | ((g<.105*bass)&outer)
        if not small:
            add(rgb,i,c["brass"],weight*power*(.54+.55*e.thump))
        if small and together and r>=4:
            # Side dials retain just their four time marks after release.
            add(rgb,i,face,(quarter<.051)*outer*.55)
        if not together or r<4:
            d = gap(u-a)
            hand = d<(.041+.014*v["flash"][j]+.012*strike)*f.knob["Blade"]
            add(rgb,i,face,hand*(.88+.38*v["flash"][j])*(1. if not small else .76+.24*strike))
            add(rgb,i,c["ivory"],(d<.018)*(.49+.42*shine)*power)
            if small and not together:
                # Reflected brass and steel minute hands on the front glass.
                led,q,rod,_,_ = v["faces"][0]
                strip = (rod>.92)==(j==1)
                add(rgb,led,face,strip*(gap(q-a)<.036)*(.63+.35*go))
    # The blade is a plane through the axle with a bright leading edge
    # and a black cut behind. Tilt on the second and fourth strikes.
    if together:
        a = v["step"]*TAU
        lean = (0.,.44,.18,.62)[act]*np.sin(a*.5)
        cut = v["x"]*np.cos(a)-v["y"]*np.sin(a)+v["z"]*lean
        side = v["y"]*np.cos(a)+v["x"]*np.sin(a)
        width = (.205+.118*bass+.086*strike)*f.knob["Blade"]
        body = abs(cut)<width
        hot = abs(cut)<.115
        add(rgb,None,c["jade"],body*(side>0)*v["depth"]*(.93+.33*go))
        add(rgb,None,c["brass"],body*(side<0)*v["depth"]*(.64+.32*go))
        add(rgb,None,c["ivory"],hot*v["depth"]*(.58+.44*shine))
        if act==2 or half:
            add(rgb,None,c["steel"],(abs(side)<.18)*v["depth"]*(.48+.4*go))
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))*(1+.25*strike)
    # Each chord imprints its own metal on the crowd dial. The centre
    # stays ivory until the piano lets go.
    i,u,edge,marks,quarter = v["faces"][0]
    j = v["next"]
    off = gap(u-v["hand"][j])
    stamp = off<.042+.017*shine
    rgb[i[stamp]] *= 1-.93*shine
    add(rgb,i,c[METAL[j]],stamp*shine*1.32)
    add(rgb,i,c["ivory"],(off<.024)*shine)
    rgb *= min(1.,.19+3*f.energy)*s.hero_light
