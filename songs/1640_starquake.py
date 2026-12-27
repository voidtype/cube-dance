"""Feel Your Pulse. An ice-blue pulsar casts opposite pencils of light onto
the frame. The kick pulls matter in, the sub bends its orbit, the snare ejects
paired shells. Each high tone pins a white-hot spot to the spinning crust.
The rotation speeds up by powers of two. A starquake knocks the poles out of
line, crimson, first slipping forward, then spinning back, finally forking."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"1641898_Feel_Your_Pulse_Original_Mix", "artist":"", "bpm":175.0, "seconds":357}
SWATCHES = {"ice":"#02c4ff", "deep":"#1045ef", "plasma":"#d7faff", "red":"#ff0225", "flare":"#ff8c89"}
KNOBS = {"beam":Knob(1.,.5,1.65), "tilt":Knob(1.,0.,2.)}
PADS = {"quake":Pad("fire","red"), "reverse orbit":Pad("toggle","ice")}
TAU = np.pi*2


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    # Project the magnetic axis onto the near and far planes. The two
    # surfaces of each truss see it at slightly different angles.
    disc = np.flatnonzero(abs(z)>.99)
    pipe = np.flatnonzero(abs(z)<=.99)
    theta = np.arctan2(y,x)/TAU
    r = np.hypot(x,y)
    return dict(hero=Hero("lead",394,992),score=Score(),disc=disc,
                az=theta[disc],near=z[disc]>0,inner=r[disc]<1.26,rad=r[disc]-1.22,
                north=y[disc]>0,diag=cube.diagonals[disc],pole=x[disc]>0,
                pipe=pipe,along=(1-z[pipe])*.5,pair=np.sign(x[pipe]*y[pipe]),
                outer=abs(x[pipe])>1.15,turn=0.,kick=9.,snap=9.,age=9.,note=0.,
                pitch=.5,bass=0.,quake=99.,start=0,edition=0,sign=1,level=.105,
                tilt=0.,drift=0.,flash=0.,phase=0.)


def add(rgb,i,c,a):
    j = np.flatnonzero(a>.009)
    rgb[i[j]] += a[j,None].astype(np.float32)*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",394,992),turn=0.,kick=9.,snap=9.,age=9.,note=0.,
                 bass=0.,quake=99.,edition=0,start=0,tilt=0.,drift=0.,flash=0.,phase=0.,level=.105)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["quake"] += b
    if s.drop:
        v.update(start=e.beats,edition=s.drops)
        if f.track and f.track.phrase:
            v["edition"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    if s.drop or f.pad["quake"].pressed:
        v.update(quake=0.,turn=.0625,drift=0.)
    age = v["quake"]
    impact = min(1.,max(0.,(11-age)/3))
    n = e.beats-v["start"]
    act = (n//32+v["edition"])%4
    mirror = 1 if n//8%2==0 else -1
    go = max(s.drive,impact)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["sign"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.125))
    low = v["bass"]
    k,a = v["kick"],v["snap"]
    kick,snap = np.exp(-k/.49),np.exp(-a/.59)
    # One two-pole sweep every four beats, then two, then four. Correct
    # the phase against the deck in small steps so the beam never jumps.
    speed = 1 if go<.45 and e.lift<.35 else 2
    if e.lift>.65 or impact or (act==3 and go>.6 and n//16%2):
        speed = 4
    reverse = (v["edition"]==2 or act==3 and n//16%2) ^ f.pad["reverse orbit"].active
    d = -1 if reverse else 1
    v["phase"] += b
    if e.beat:
        v["phase"] = 0.
    adjust = 0.
    if getattr(f.audio,"beat_confidence",0.)>.4:
        err = f.audio.beat-v["phase"]
        adjust = (err-round(err))*min(1.,b*2.)
        v["phase"] += adjust
    v["turn"] = (v["turn"]+d*(b+adjust)*speed/8)%1.
    v["drift"] += b*(.31+.84*low)
    tilt = (.09*impact+.045*s.storm)*np.cos(v["drift"])+.027*low*mirror
    v["tilt"] += (tilt-v["tilt"])*(1-np.exp(-b/.21))
    bend = v["tilt"]*f.knob["tilt"]
    red = max(impact,min(1.,s.storm*(1. if v["edition"] else 0.)))
    jet = c["ice"]*(1-red)+c["red"]*red
    halo = c["deep"]*(1-red)+c["red"]*red*.66
    peak = c["plasma"]*(1-red)+c["flare"]*red
    turn = v["turn"]
    if age<3:
        turn += .0625*int(age)  # missed ticks
    v["age"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["age"]>.24):
        v.update(age=0.,pitch=h.pitch,note=turn+.06+.35*h.pitch,flash=1.)
    v["flash"] *= np.exp(-b/.48)
    song = max(v["flash"],h.level*.84)
    i,near = v["disc"],v["near"]
    # A shear between the two poles. Across the back the beam lags,
    # so the moving direction can be read even when a pole hits a corner.
    phi = v["az"]-turn-v["rad"]*(.056+.08*low)
    phi = phi+np.where(near,0.,.09*d+.05*np.sin(v["drift"])).astype(np.float32)
    phi += bend*np.where(v["north"] if act%2 else v["pole"],1.,-1.).astype(np.float32)
    q = d*(.5*np.rint(phi*2)-phi)
    width = (.022+.012*go+.009*kick+.017*impact)*f.knob["beam"]
    beam = np.clip((width-abs(q))*170+.5,0,1)
    trail = np.clip(1-(q-width)/(.047+.046*low),0,1)*(q>width)
    strength = np.where(near,1.,.36*go*(v["inner"]| (impact>.5))).astype(np.float32)
    add(rgb,i,halo,trail*near*(.53+.36*low))
    add(rgb,i,jet,beam*strength*(.67+.24*kick+.36*impact))
    add(rgb,i,peak,(abs(q)<width*.32)*strength*(.47+.26*kick))
    if v["edition"]>=3 or act==2:
        twin = abs(q+.13+.04*np.sin(v["drift"]))
        add(rgb,i,jet,(twin<.022)*near*go*(.53+.47*impact))

    # Accretion. A kick closes a pair of arcs around the leading pole.
    # After sixteen beats the feed switches to the other side of the axis.
    feed = abs(abs(q)-.235*max(0.,1-k*1.31))
    inner = v["inner"] if n//16%2 else ~v["inner"]
    add(rgb,i,jet,(feed<.038)*inner*near*kick*go)
    crust = v["diag"] & (v["north"]==v["pole"] if mirror==1 else v["north"]!=v["pole"])
    add(rgb,i,halo,crust*near*go*(.36+.57*low))
    # The snare throws a shell down the axis and splits it at the back.
    j,z = v["pipe"],v["along"]
    side = v["pair"]*v["sign"]
    front = abs(z-(1.18*a+.08*side))
    add(rgb,j,peak,(front<.15)*go*snap*.75)
    belt = abs(z-(.16+.54*low+.16*side*np.sin(v["drift"])))
    add(rgb,j,halo,(belt<.095+.065*low)*go*(.51+.36*low))
    add(rgb,j,jet,(belt<.068)*go*v["outer"])
    if impact:
        split = abs(z-.5-.42*side*np.cos(np.pi*age))
        add(rgb,j,c["red"],(split<.17)*impact)
        add(rgb,i,c["red"],v["diag"]*near*impact*(abs(q)<.155))
    wind = max(0.,min(1.,s.togo/8))
    rgb *= s.light*(.18+.82*wind)*(1-.23*song)
    # A new lead tone leaves a fixed polar cap shining as the axis moves
    # out from under it. A pitch jump releases the old one on the spot.
    cap = v["az"]-v["note"]
    gap = abs(cap-.5*np.rint(2*cap))
    spot = np.clip((.026+.019*song-gap)*140,0,1)
    add(rgb,i,c["plasma"],near*spot*song*s.hero_light*.81)
    rgb *= min(1.,.32+3*f.energy)*(1+.34*impact)
    # Through a corner a narrow jet catches many more strips at once.
    # Trim those peaks without retiming the tips or softening the attack.
    level = float(rgb.mean())
    v["level"] += (level-v["level"])*(1-np.exp(-b/.53))
    if level>v["level"] and age>.85:
        rgb *= .49+.51*v["level"]/max(level,.002)
    # Keep the overlapping blue-white cores below a hard white flash.
    np.minimum(rgb[:,1],.77,out=rgb[:,1])
    np.minimum(rgb[:,2],.94,out=rgb[:,2])
