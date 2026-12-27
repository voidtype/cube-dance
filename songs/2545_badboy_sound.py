"""A black sound van on ultraviolet suspension sets off every car alarm
in the street. The eight indicators complain at different speeds. When
the bass parks out front the doors fly open, revealing two huge subs,
and all the alarms fall in step. A second stack fits inside the doors
on the next drop. On the last the whole box rocks from side to side."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Badboy Sound", "artist":"Wolfgang Gartner", "bpm":126.0, "seconds":222}
SWATCHES = {"uv":"#4900ff", "rubber":"#8909ed", "coil":"#ff23aa",
            "alarm":"#ff9100", "chrome":"#ffcfed"}
KNOBS = {"excursion":Knob(1.,.4,1.6), "ride":Knob(1.,.32,2.1)}
PADS = {"alarm":Pad("fire","alarm"), "doors":Pad("hold","coil")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    scale = np.maximum(abs(x),abs(z))
    X,Z = x/scale,z/scale
    loop = np.where(Z>=abs(X),X,np.where(X>=abs(Z),2-Z,np.where(Z<=-abs(X),4-X,6+Z)))/2
    bottom = np.flatnonzero(cube.rails & (y<0))
    roof = np.flatnonzero(cube.rails & (y>0))
    return dict(score=Score(),hero=Hero("lead",358,1230),sub=Hero("bass",46,216),a=a,
                floor=bottom,roof=roof,post=np.flatnonzero(cube.posts),corner=np.flatnonzero(cube.corners),
                street=loop.astype(np.float32), face=(abs(z)>abs(x)),
                rates=np.array([1.46,1.7,2.1,1.82,2.32,1.33,1.59,2.65]),
                position=-.29, park=0., start=0, drop=0, t=0., low=0., dial=.4, loud=0.,
                lamps=np.zeros(8), panic=9., kick=9., snap=9., subhit=9., note=9., tilt=1, clang=1)


def add(rgb,i,hue,v):
    j = np.flatnonzero(v>.007)
    rgb[i[j]] += hue*v[j,None]


def band(off,width):
    return np.clip((width-abs(off))*36+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",358,1230),sub=Hero("bass",46,216),position=-.29,park=0.,
                 start=0,drop=0,t=0.,low=0.,dial=.4,loud=0.,lamps=np.zeros(8),
                 panic=9.,kick=9.,snap=9.,subhit=9.,note=9.,tilt=1,clang=1)
    h,a,sub = v["hero"],v["a"],v["sub"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    sub.hear(f.audio,e,f.dt,s.span)
    v["t"] += b
    t = v["t"]
    if s.drop:
        v.update(start=e.beats,drop=s.drops,position=0.,park=1.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    n,d = e.beats-v["start"],v["drop"]
    accent = max(0.,min(1.,(13-s.since)/5))
    go = max(s.drive,accent)
    v["panic"] = 0. if f.pad["alarm"].pressed else v["panic"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["subhit"] = 0. if sub.note or s.drop else v["subhit"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["clang"] *= -1
    v["note"] += b
    if h.note or (h.on and abs(v["dial"]-h.pitch)>.17 and v["note"]>.25):
        v.update(note=0.,dial=h.pitch,tilt=-v["tilt"])
    k,r = v["kick"],v["snap"]
    v["low"] += (.6*sub.level+.4*e.rumble-v["low"])*(1-np.exp(-b/.11))
    low = v["low"]
    v["loud"] = max(h.level*.74,np.exp(-v["note"]/.43))
    # The doors close when the weight falls away. The crowd can keep
    # them open and play the speakers by hand through a breakdown.
    goal = max(float(f.pad["doors"].held),accent,min(go,s.storm*1.55) if d else 0.)
    v["park"] += (goal-v["park"])*(1-np.exp(-b/.86))
    park = v["park"]
    if park<.5:
        v["position"] += b*f.knob["ride"]*(.036+.104*low+.11*e.thump)
        v["position"] %= 4
    else:
        v["position"] *= np.exp(-b/.3)
    # A pool of purple under the wheelbase. Two black cut-outs spin
    # inside it. When it stops, the front step unfolds on the kick.
    i = v["floor"]
    u = v["street"][i]
    offset = (u-v["position"]+2)%4-2
    wheel = abs(abs(offset)-(.26+.06*e.thump))
    chassis = band(offset,.37+.13*low+.07*park)
    add(rgb,i,c["uv"],chassis*(wheel>.087)*(.72+.44*low))
    add(rgb,i,c["coil"],chassis*band(wheel-.077,.019)*(.42+.57*e.thump))
    sill = abs(a.x[i])-(.12+.74*min(1.,k*1.8))
    front = v["face"][i] & (a.z[i]>0)
    add(rgb,i,c["rubber"],band(sill,.17+.09*go)*front*max(0.,1.32-k))
    # When the van disappears round the back, a pair of inset
    # amber lamps on the kerb show which way it has gone.
    kerb = band(abs(a.x[i])-.65,.085)*front*(1-chassis)
    add(rgb,i,c["alarm"],kerb*(.22+.37*low)*(1-park))
    # A tap on the roof becomes a double smack of the open doors.
    i = v["roof"]
    x,z = a.x[i],a.z[i]
    wide = min(1.,s.since*1.5)
    spread = .08+.78*wide if s.since<.9 else .34+.43*low
    hinge = abs(x)-spread
    front = v["face"][i] & (z>0)
    add(rgb,i,c["uv"],front*band(hinge,.16+.052*park)*(.53+.45*go))
    clap = abs(x)-(.84-.79*min(1.,r*2.1))
    add(rgb,i,c["alarm"],front*band(clap,.195)*max(0.,1.16-r)*(.51+.38*go))
    # The cymbal shivers along one rain gutter. Each side gets the answer.
    gasket = (x*v["clang"]>0)&(~v["face"][i])
    shimmer = np.sin(22*z+5*t)>.53
    add(rgb,i,c["chrome"],gasket*shimmer*min(1.,2.4*e.air)*go*.56)
    # Independent alarms wake in the van's wake. On the downbeat the
    # alarm circuits cut out, then the whole street takes its tempo.
    i = v["corner"]
    idx = a.near[i]
    v["lamps"] *= np.exp(-b/12)
    passed = abs((np.array([2.5,3.5,2.5,3.5,1.5,.5,1.5,.5])-v["position"]+2)%4-2)<.37
    v["lamps"][passed] = 1.
    slow = (.5+.5*np.cos(2*np.pi*(t/v["rates"]+np.arange(8)*.23)))**3
    tick = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    pulse = (.5+.5*np.cos(2*np.pi*tick))**2
    glow = (1-park)*slow*(.28+.72*v["lamps"])+park*(.13+.87*pulse)
    glow = np.maximum(glow,max(0.,1-v["panic"]))
    if s.since<.76:
        glow *= 0.
    mask = (a.z[i]>0) | ((a.x[i]*a.y[i]*(1-2*(n//8%2))>0)&f.cube.diagonals[i])
    add(rgb,i,c["alarm"],glow[idx]*mask*(.9-.38*f.cube.diagonals[i]))
    # A kick hoists the suspension and a clap rolls the opposite
    # edge down, each from a different corner of the cabinet.
    i = v["post"]
    y,x,z = a.y[i],a.x[i],a.z[i]
    face = z>0
    bounce = np.sin(np.pi*min(1.,k/1.24))
    rise = y+.81-(.62+.51*go)*bounce
    punch = np.clip(1.33-k,0,1)
    add(rgb,i,c["uv"],band(rise,.144+.105*low)*punch*np.where(face,1.,.08*go))
    fall = y-.82+min(1.,1.54*r)*1.57
    add(rgb,i,c["coil"],band(fall,.125)*max(0.,1.13-r)*face*np.where(x*v["clang"]>0,1.,.33))
    # Distorting woofer surrounds seen in cross section. The rubber
    # lip and moving coil are separated by a hard black annulus.
    rock = (.43 if d>=3 else .09)*np.cos(.78*(s.since if d else t))*x
    centre = .12*low+.19*x*v["tilt"]*(1-park)+rock
    double = (d==2 and s.since<32) or (s.scene%3==1 and park>.45)
    local = y-centre
    if double:
        local = (abs(y)-.43-.38*centre)*2
    elif n//16%2:
        local += .21*np.cos(t*.84)*np.sign(x)
    radius = abs(local)
    stroke = np.exp(-v["subhit"]/.43)
    size = .28+(.29*low+.13*stroke)*f.knob["excursion"]
    rim = band(radius-size,.072+.043*park)
    coil = band(radius-.47*size,.047+.015*park)
    weight = (.38+.4*go+.33*park)*np.where(face,1.,.04*park)
    add(rgb,i,c["rubber"],rim*weight)
    add(rgb,i,c["coil"],coil*weight*(.62+.4*stroke))
    if park>.08:
        # Bass pressure travels through the opened van in rings.
        i = v["floor"] if n//8%2 else v["roof"]
        zz = a.z[i]
        blast = zz-.86+1.84*min(1.,v["subhit"]*1.28)
        add(rgb,i,c["uv"],(~v["face"][i])*band(blast,.26+.12*low)*park)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    # Put a black slot through each moving grille so its inner
    # pink ring is clear even while the suspension is up.
    i = v["post"]
    rgb[i[face & (abs(radius-.72*size)<.045)]] *= .06
    # The high, bent synth strikes the speaker cap, hopping between
    # drivers with each note. Its pitch shifts the cap off centre.
    i = v["post"]
    pin = local-(v["dial"]-.5)*.31
    cap = band(pin,.079+.047*h.level)
    chosen = x*v["tilt"]>0
    hot = np.where(chosen,1.,.24+.61*accent)
    add(rgb,i,c["chrome"],cap*hot*face*(.3+.72*v["loud"])*s.hero_light)
    rgb *= min(1.,.22+3.5*f.energy)
