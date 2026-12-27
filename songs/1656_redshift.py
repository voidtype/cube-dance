"""An emission spectrum. Two lemon lines, one scarlet and one electric cyan
stand on the front rods. Each stab excites a new gas, with its own spacing.
The first drop displaces the spectrum, the second stretches it red from left
to right and the third tears a binary star apart. In between the two spectra
eclipse each other and the bass splits each line into a pair."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Emissions", "artist": "Audio", "bpm": 172.0, "seconds": 356}
SWATCHES = {"doublet": "#fff109", "hydrogen": "#ff0421", "helium": "#00ffd5",
            "hot": "#d3fff2", "far": "#a60010"}
KNOBS = {"slit": Knob(1,.52,1.48), "velocity": Knob(1,.3,1.8)}
PADS = {"recede": Pad("fire","hydrogen"), "binary": Pad("toggle","helium")}
# Four sets of lines across the glass. The first two are always close together.
LINES = np.array([[-.71,-.54,.24,.73],[-.29,-.12,.84,-.87],
                  [.36,.53,-.69,-.14],[.02,.19,-.38,.62]],np.float32)
GRID = 384


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)/1.3
    post = np.flatnonzero(cube.posts)
    flat = np.flatnonzero(~cube.posts)
    # Four long rods of each upright form the entrance slit. Fold the
    # dispersed light around the corners onto the two side rails.
    lane = (abs(x[post])>.934).astype(int)+2*(abs(z[post])>.934)
    u = np.where(abs(z)>.79,x,np.sign(x)*(1.95-z))
    u = np.where(z<-.79,4-x,u)
    return dict(hero=Hero("stab",310,1170), score=Score(),
                post=(post,x[post],y[post],z[post],lane),
                glass=(flat,u[flat],np.sign(y[flat]),z[flat],cube.diagonals[flat]),
                gap=abs(np.linspace(-1.25,1.25,GRID,endpoint=False,dtype=np.float32)[:,None,None]-LINES),
                lamp=np.zeros(4,np.float32), gas=0, age=9., flight=99.,
                kick=9., clap=9., bass=0., move=0., start=0, order=0, clock=0., )


def add(rgb,i,colour,p):
    k = np.flatnonzero(p>.012)
    rgb[i[k]] += colour*p[k,None]


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("stab",310,1170), age=9., flight=99., kick=9., clap=9.,
                 bass=0., move=0., start=0, order=0, gas=0)
        w["lamp"][:] = 0
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    w["clock"] += b
    w["age"] += b
    w["flight"] += b
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+b
    w["clap"] = 0. if e.snap else w["clap"]+b
    if s.drop:
        w.update(start=e.beats,order=s.drops,move=0.)
        if f.track and f.track.phrase:
            w["order"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time)
    if s.drop or f.pad["recede"].pressed:
        w["flight"] = 0.
        w["lamp"][:] = .94
    n = e.beats-w["start"]
    act = (n//32+w["order"])%4
    t = w["flight"]
    launch = min(1.,max(0.,(11-t)/3))
    phrase = f.track.phrase if f.track else None
    thin = bool(phrase and phrase.kind in ("intro","up","down","outro"))
    go = max(launch,s.drive*(.22 if thin else 1.))
    width = f.knob["slit"]
    flip = 1 if n//8%2 else -1
    twin = f.pad["binary"].active or (w["order"]>=3 and t<16) or (act==3 and go>.6)
    # A gas stays excited after its attack. Successive stabs light different
    # sets, keeping the clean yellow pair as a fixed reference between calls.
    w["lamp"] *= np.exp(-b/(2.1+go*1.6))
    if h.note or s.drop:
        w["gas"] = (w["gas"]+1+int(h.pitch>.47))%4
        w["lamp"][w["gas"]] = 1.
        w["age"] = 0.
    w["lamp"][0] = max(w["lamp"][0],.7)
    if thin:
        w["lamp"][2] = max(.41,w["lamp"][2])
    if go>.55:
        w["lamp"][1+n//16%3] = max(.54,w["lamp"][1+n//16%3])
    hot = max(np.exp(-w["age"]/.37),.73*h.level)
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-b*9))
    low = w["bass"]
    k,clap = w["kick"],w["clap"]
    # Doppler displacement along both gratings. First a single recoil,
    # then a sustained stretch, then two sources moving apart.
    speed = f.knob["velocity"]
    red = launch*(1-np.exp(-t*2.5))
    drift = .0
    if launch:
        drift = (1-np.exp(-t*.56)) if w["order"]==1 else (.14*t+.21*np.sin(1.4*t))
    elif go>.45:
        if e.kick:
            w["move"] += .12*flip
        drift = (.18*np.sin(.61*w["clock"]), w["move"], .24*np.sin(w["clock"]*.37), .08*flip)[act]
    shift = drift*speed
    stretch = 1+.24*red+.13*low*go
    i,u,side,z,lace = w["glass"]
    split = np.sign(u) if twin else (side if n//16%2 and not launch else 1.)
    sample = (u-shift*split)/stretch
    if act==2 and go>.5 and not launch:
        sample = abs(sample)*1.29-.83
    idx = np.floor((sample+1.25)*(GRID/2.5)).astype(int)%GRID
    # Resolve each spectral line once on the optical scale, not once per LED.
    gap = w["gap"]
    slit = width*(.041+.002*go-.004*launch)
    strength = w["lamp"][None,:,None]
    energy = np.clip((slit-gap)*95+.5,0,1)*strength
    # Low frequencies split the red and cyan lines into two distinct peaks.
    if go>.35 and launch<.45:
        satellite = abs(gap[:,:,2:]-(.048+.091*low))
        energy[:,:,2:] = np.maximum(energy[:,:,2:],(satellite<slit*.48)*strength*.7*low)
    plate = energy.max(axis=1)
    near = np.where(z>.7,1.,np.where(z>-.18,.33+.24*go,.07*launch))
    power = near*(.78+.15*go+.17*launch)*(~lace | (launch>.1))
    yellow = np.maximum(plate[:,0],plate[:,1])[idx]
    cyan = plate[idx,3]
    scarlet = plate[idx,2]
    add(rgb,i,c["doublet"],yellow*power*(1-red))
    add(rgb,i,c["helium"],cyan*power*(1-red))
    add(rgb,i,c["hydrogen"],np.maximum(scarlet,red*np.maximum(yellow,cyan))*power)
    # Kick opens two jaws in the floor. The snare strikes a white comparison
    # line across the roof and its cyan reflection runs back from the ends.
    if k<1:
        fork = abs(abs(u)-.12-1.66*k)
        add(rgb,i,c["hydrogen"],(side<0)*(fork<.27)*go*(1-k)*1.15)
    if clap<.88:
        compare = abs(u*flip+.92-2.47*clap)
        add(rgb,i,c["hot"],(side>0)*(compare<.22)*go*(1-clap))
        add(rgb,i,c["helium"],(side>0)*(abs(abs(u)-1.08+clap)<.135)*go*.74)
    rgb *= s.light*(.2+.8*max(0.,min(1.,s.togo/8)))

    # The entrance slit. A stab ignites one entire upright filament. Its
    # neighbours are clipped sharply by a moving occulting edge.
    j,x,y,z,lane = w["post"]
    front = z>0
    right = x>0
    key = (lane+2*right+(n//16)%4)%4
    chosen = (key==w["gas"]) & front
    direction = np.sign(x) if twin else flip
    height = y*direction
    level = -.36+.87*low+.34*go
    if act==1:
        height = abs(y)*2-1
    elif act==2:
        height = y*np.sign(x)+.36*np.sin(1.24*w["clock"])
    screen = (height<level)&(height>level-.75-.14*go)
    if t<10:
        screen = abs(y-.37*np.sin(1.6*t+2*x))<.55
    open_ = screen & (front | ((lane==2)&(go>.6)))
    lamp = w["lamp"][key]
    gate = max(.18,min(1.,s.togo/7))*s.light
    light = open_*(.13+.12*go+.69*lamp)*gate
    add(rgb,j,c["doublet"],(key<2)*light*(1-red))
    add(rgb,j,c["helium"],(key==3)*light*(1-red))
    add(rgb,j,c["hydrogen"],np.maximum((key==2)*light,red*light))
    if k<.94:
        add(rgb,j,c["hydrogen"],front*(abs(y+1-2.2*k)<.23)*go*(1-k)*gate)
    if clap<1.08:
        add(rgb,j,c["helium"],front*(abs(y-1+1.9*clap)<.16)*go*(1-clap*.86)*gate)
    if thin:
        # A faint line on the opposite bank marks the rest wavelength.
        add(rgb,j,c["helium"], front*(key==(w["gas"]+2)%4)*(abs(y)<.64)*gate*.35)
    rgb[j[chosen]] *= .13
    tone = (c["doublet"],c["doublet"],c["hydrogen"],c["helium"])[w["gas"]]
    add(rgb,j,tone*(1-red)+c["hydrogen"]*red,chosen*(.51+.54*hot)*s.hero_light)
    add(rgb,j,c["hot"],chosen*(abs(y-.61*flip)<.27)*hot*s.hero_light)
    rgb *= min(1.,.16+3.6*f.energy)
