"""Freeway of Love. A long low Cadillac in the spray booth. Each sax attack
moves the gun a stroke and the paint stays wet behind it. The bass lifts the
fins, the kick punches out the wheel arches, the snare whips the heater past.
At the hook the masking peels off from the middle in two silver curls. The
shutter rolls up and the car slides out, next time tail first."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Freeway Of Love", "artist": "Aretha Franklin", "bpm": 125.48, "seconds": 247}
SWATCHES = {"primer":"#80869b", "pink":"#ff0064", "candy":"#ec0045",
            "heat":"#ff680a", "chrome":"#d4f5ff", "gloss":"#ffb196"}
KNOBS = {"fan":Knob(1,.5,1.7), "fins":Knob(1,.35,1.45)}
PADS = {"recoat":Pad("fire","pink"), "peel":Pad("fire","chrome")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # A continuous sill from the tip of one fin to the other. The strips
    # on the outer lip are masked off, including the corner lacing.
    front = z>.78
    body = np.flatnonzero(front & (cube.posts | (y<0)))
    u = np.where(cube.posts[body], np.sign(x[body])*(1.0+y[body]+1),x[body])
    rim = ((z[body]>.955) & (np.maximum(abs(x[body]),abs(y[body]))>.95)) | cube.diagonals[body]
    lamp = np.flatnonzero(front & ~cube.posts & (y>0))
    door = np.flatnonzero(cube.rails & (abs(z)<.78) & (abs(x)>.78))
    return dict(hero=Hero("lead",324,1060),score=Score(),body=body,u=u,rim=rim,
                grain=g.grain[body], fold=(g.lane[body]-.5).astype(np.float32),
                lamp=lamp,x=x[lamp], door=door,z=z[door],top=y[door]>0,right=x[door]>0,
                coat=np.zeros(len(body),np.float32), target=-1., gun=-1., stroke=1,
                t=0., crack=9., kick=9., ping=9., bass=0., pitch=.5, peel=99.,
                scene=0, start=0, side=1, stage=-1, heater=0., gloss=0.)


def lay(rgb,i,col,level):
    j = np.flatnonzero(level>.018)
    if j.size:
        rgb[i[j]] += level[j,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",324,1060),target=-1.,gun=-1.,stroke=1,crack=9.,kick=9.,
                 ping=9.,bass=0.,peel=99.,scene=0,start=0,stage=-1,gloss=0.)
        v["coat"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(scene=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            v["scene"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    v["peel"] = 0. if s.drop or f.pad["peel"].pressed else v["peel"]+b
    age = v["peel"]
    n = e.beats-v["start"]
    act = (s.scene+max(0,v["scene"]-1))%4
    hot = min(1.,max(0.,(10-age)/2))
    go = max(hot,s.drive)
    v["t"] += b
    t = v["t"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.19))
    bass = v["bass"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    if e.snap:
        v["side"] *= -1
    pop = np.exp(-v["kick"]/.39)
    slap = np.exp(-v["crack"]/.6)
    v["ping"] += b
    v["gloss"] *= np.exp(-b/1.4)
    # Start another panel every eight bars. The gun goes an extra
    # half-stroke on a high note and a long held note draws it on.
    if s.scene!=v["stage"] or f.pad["recoat"].pressed:
        v["coat"] *= .18
        v["stage"] = s.scene
    if h.note or (h.on and v["ping"]>.26 and abs(h.pitch-v["pitch"])>.17) or f.pad["recoat"].pressed:
        v.update(ping=0.,pitch=h.pitch)
        if abs(v["target"])>1.28:
            v["stroke"] = -int(np.sign(v["target"]))
        v["target"] += v["stroke"]*(.5+.64*h.pitch)
        if f.pad["recoat"].pressed:
            v.update(gloss=1.,target=1.6*v["stroke"])
    v["target"] = min(1.68,max(-1.68,v["target"]+v["stroke"]*.18*b*h.level))
    v["gun"] += (v["target"]-v["gun"])*(1-np.exp(-b/.3))
    note = max(h.level,np.exp(-v["ping"]/.58),v["gloss"])
    i,u = v["body"],v["u"]
    r = abs(u)
    lane = v["fold"]
    # The body slews sideways when it leaves. Later choruses reverse,
    # split the reflection, then roll the highlight from bumper to fin.
    way = 1 if v["scene"]%2 else -1
    slide = way*hot*.85*np.sin(min(1.,max(0.,(age-1.3)/4))*np.pi)
    if act==1:
        slide += .28*np.sin(.78*t)*go
    if act==3:
        slide += v["side"]*.32*slap
    gun = v["gun"]
    delta = (r-abs(gun) if act==2 else u-gun) + lane*.21*v["stroke"]
    width = (.24+.28*note)*f.knob["fan"]
    fan = np.clip(1.22-abs(delta)/width,0,1)
    mist = (v["grain"]<fan*.7)*note
    coat = v["coat"]
    coat *= np.exp(-b/13)
    np.maximum(coat,fan*note,out=coat)
    # A distinct gap between the chrome and the wet paint over each wheel.
    wheel = abs(abs(u-slide)-.59)
    arch = abs(wheel-(.105+.19*pop))<.09+.05*pop
    fin = (r>1.03)&(r<1.1+(.36+.53*bass+.12*hot)*f.knob["fins"]+.16*lane+.45*slide*np.sign(u))
    silhouette = ((r<1.04)&(wheel>.074+.086*pop)) | fin
    lip = v["rim"]
    metal = silhouette & ~lip
    wet = np.maximum(coat,.93*hot)
    lay(rgb,i,c["primer"],metal*(1-wet)*(.42+.19*go))
    lay(rgb,i,c["pink"],metal*wet*(.76+.28*go))
    lay(rgb,i,c["candy"],fin*lip*(.46+.5*bass))
    lay(rgb,i,c["heat"],arch*(.13+.49*pop)*(.44+.56*go))
    # Infrared lamps cross the booth. A clap sends the nearest one
    # skimming back in the other direction. The hats glint off the tape.
    v["heater"] += b*(.29+.39*go+.28*bass)
    k,x = v["lamp"],v["x"]
    at = .81*np.sin(v["heater"])
    hit = v["side"]*(.94-2.6*min(.75,v["crack"]))
    lamp = abs(x-at)<.19+.08*bass
    if n//8%2:
        lamp |= abs(x+at)<.14
    lay(rgb,k,c["heat"],lamp*(.43+.43*go))
    lay(rgb,k,c["gloss"],(abs(x-hit)<.34)*slap*(.5+.56*go))
    lay(rgb,k,c["chrome"],(abs(x*4-np.rint(x*4))<.14)*min(.54,1.6*e.air)*go)
    j,z = v["door"],v["z"]
    reflection = abs(z-at*.83)<.18+.16*pop
    lay(rgb,j,c["heat"],reflection*v["top"]*(.29+.51*go))
    lay(rgb,j,c["pink"],~v["top"]*(abs(z+.68-1.95*v["kick"])<.28)*go)
    # Masking tape snapping up in two curls. Only the revealed lip
    # shines. The shutter rises out of the fins and folds into the roof.
    clear = (age*2.3+.36) if way>0 else (2.7-age*2.3)
    peeled = (r-clear)*way < 0
    if v["scene"]>=3:
        # Last coat: both ends come off at once towards the headlights.
        peeled = abs(r-1.13)>1.09-1.15*age
    chrome = lip & peeled & (silhouette | (age<1.25)) & (bool(v["scene"]) or hot>.1)
    shine = np.clip(1-abs(u-slide-1.56*np.sin(.84*t))/.46,0,1)
    lay(rgb,i,c["chrome"],chrome*(.12+.3*s.storm+.52*hot+.4*shine)*(s.calm<6))
    if hot:
        curl = abs(r-clear)<.29
        if v["scene"]>=3:
            curl = abs(abs(r-1.13)-1.09+1.15*age)<.16
            lay(rgb,i,c["pink"],(r>1.05)*(r<2.64-.76*min(2.,age))*hot)
        slat = abs(r-(1.1+min(1.65,age*.77)))<.45
        lay(rgb,i,c["chrome"],(curl | slat)*hot*(.36+.64*lip))
        lay(rgb,k,c["pink"],(abs(x-slide)<.57)*hot*(age>1.4))
        lay(rgb,j,c["chrome"],(abs(z-.72+1.52*(age%2))<.32)*hot)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*(1-.18*note)
    # The white-hot middle of the gun, a speckled edge, and a wet
    # reflection dragged along the panel behind it.
    rgb[i[fan>.5]] *= .23
    lay(rgb,i,c["pink"],(fan*.96+mist*.54)*s.hero_light)
    lay(rgb,i,c["gloss"],(abs(delta)<.063+.056*note)*(.56+.61*note)*s.hero_light)
    lay(rgb,i,c["chrome"],(abs(delta+.24*v["stroke"])<.047)*note*s.hero_light)
    rgb *= min(1.,.22+3.2*f.energy)
