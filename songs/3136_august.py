"""All I Need. Through the glass of a parked car a small blue shape breathes.
On each vocal it fogs the window. The marmalade heat above it creeps lower,
stopping a little closer with each bass phrase. A sharp drum makes the pane
flex. At the piano climax an elbow comes through the upper right corner.
Tempered glass spiders out, hangs, then falls in lumps. Cold evening air
floods the floor, the heat spills out and the blue shape takes one long breath.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"All I Need","artist":"Radiohead","bpm":177.22,"seconds":226}
SWATCHES = {"heat":"#ff5800","honey":"#ffac21","breath":"#93c1ff","air":"#047fff","glass":"#e2fcff"}
KNOBS = {"heat":Knob(1,.4,1.32),"lungs":Knob(1,.55,1.65)}
PADS = {"break":Pad("fire","glass"),"fresh air":Pad("hold","air")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    near = z>.73
    top = cube.rails & (y>0)
    floor = cube.rails & (y<0)
    side = abs(x)>abs(z)
    along = np.where(side,z,x)
    # A toughened pane divides into little polygons. All LEDs in one
    # chip release together, with longer cracks on the outer chords.
    front = np.flatnonzero(near)
    dx,dy = x[front]-.83,y[front]-.58
    r = np.hypot(dx,dy)
    ids = np.floor((x[front]+1)*15).astype(int)+32*np.floor((y[front]+1)*15).astype(int)
    delay,shine = cube.rng.random((2,1024)).astype(np.float32)[:,ids]
    seam = np.cos(17*np.arctan2(dy,dx)+1.6*np.sin(7*r))
    shadow = np.where(z>.73,1.,np.where(z>-.4,.54,.0)).astype(np.float32)
    return dict(score=Score(),hero=Hero("voice",280,820),x=x,y=y,z=z,along=along,near=near,
                top=np.flatnonzero(top),low=np.flatnonzero(floor),post=np.flatnonzero(cube.posts),
                corners=np.flatnonzero(cube.corners),diag=cube.diagonals,depth=shadow,
                front=front,r=r,seam=seam,delay=delay,shine=shine,
                t=0.,breath=0.,age=999.,start=0,kick=9.,tap=9.,voice=9.,sigh=0.,heat=0.,
                level=0.,pressure=0.,lean=0.,pitch=.5)


def add(rgb,i,intensity,tone):
    p = np.flatnonzero(intensity>.01)
    if p.size:
        rgb[i[p]] += intensity[p,None]*tone


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("voice",280,820),t=0.,breath=0.,age=999.,start=0,kick=9.,
                 tap=9.,voice=9.,sigh=0.,heat=0.,level=0.,pressure=0.,lean=0.,pitch=.5)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["t"] += b
    if s.drop or f.pad["break"].pressed:
        a.update(age=0.,start=e.beats)
    else:
        a["age"] += b
    age,t = a["age"],a["t"]
    opened = max(0.,min(1.,(12-age)/3))
    cool = max(float(f.pad["fresh air"].held),min(1.,age/4)*max(0.,min(1.,(32-age)/12)),
               min(1.,age/4) if s.drops else 0.)
    n = e.beats-a["start"]
    act = n//32%4
    # Pick up the cabin pressure even if the deck cues into a later verse.
    if f.track and getattr(f.track,"phrases",None) and not s.drops:
        phrases = sum(p.time <= (f.track.elapsed or 0.) for p in f.track.phrases)
        a["pressure"] = max(a["pressure"],min(.94,.032*phrases))
    go = max(s.drive,opened)
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+b
    a["tap"] = 0. if e.snap else a["tap"]+b
    a["voice"] += b
    if h.note:
        a.update(voice=0.,pitch=h.pitch)
    a["sigh"] += (h.level-a["sigh"])*(1-np.exp(-b/.42))
    a["level"] += (e.rumble-a["level"])*(1-np.exp(-b/.32))
    bass = a["level"]
    # The car gets hotter in steps, even in between choruses. A pause
    # in the low end buys a little room, never all of it back.
    if e.beat and n%8==0:
        a["pressure"] = min(1.,a["pressure"]+.018*go+.008*bass)
    a["heat"] += ((.16+.52*a["pressure"]+.32*bass)*f.knob["heat"]-a["heat"])*(1-np.exp(-b/3))
    heat = min(1.,a["heat"])*(1-cool)
    a["breath"] += b*(.52+.96*heat+.26*a["sigh"])
    inhale = (.5-.5*np.cos(a["breath"]))**1.7
    a["lean"] += (((n//16%2)*2-1)-a["lean"])*(1-np.exp(-b/3))
    lean = a["lean"]
    k,clap = a["kick"],a["tap"]
    x,y,z = a["x"],a["y"],a["z"]
    # Roof in two skins. The denser strata drift against one another.
    i = a["top"]
    u = a["along"][i]
    warp = .21*np.sin(u*5+t*.29)+.18*lean
    shimmer = np.sin(8*u+3*warp-t*.46)+.46*np.sin(15*u+t*.71)
    if act==0:  # a hard patch of sun, creeping across the glass
        sun = abs(u-.34*lean+warp)<.38+.41*heat
    elif act==1:  # a split reflection on the two panes
        sun = abs(abs(u)-.47-.19*np.sin(.44*t))<.29
    elif act==2:  # the whole upper seal, swelling towards the centre
        sun = abs(u)>.62-.47*bass
    else:
        sun = np.sin(6*u+lean+t*.48)>.0
    trapped = (y[i]>.87) & (z[i]>.05) & sun
    hot = (trapped|((shimmer>.59)&(z[i]>-.25)))*a["depth"][i]
    add(rgb,i,hot*(.48+.54*heat)*(1-cool),c["heat"])
    add(rgb,i,hot*(shimmer>.82)*(.38+.35*e.air)*(1-cool),c["honey"])
    # A broad flex crosses the pane off centre on the backbeat.
    bow = abs(u-.35*lean)
    arc = (abs(bow-clap*1.22)<.21)*max(0.,1-clap*.66)*go
    add(rgb,i,arc*(z[i]>-.25),c["glass"] if cool>.5 else c["honey"])

    # A hot ceiling comes down in sloping layers. The kick makes it dip
    # sharply, while the bass changes the thickness of the trapped layer.
    i = a["post"]
    v,side,depth = y[i],x[i],a["depth"][i]
    line = .69-1.12*heat+.19*side*lean+.085*np.sin(t*.45+3*side)
    line -= .26*e.thump*go
    if act==1:
        line += .29*side*np.sin(t*.38)
    elif act==2:
        line += .21*np.cos(t*.7+side)
    elif act==3:
        line -= .24*(side*lean>0)
    dist = v-line
    if cool<.99:
        thick = .20+.34*bass
        skin = (dist>0)&((dist<thick)|((abs(side)>.89)&(np.sin(14*v+t*.37)>0)))
        add(rgb,i,skin*depth*(.59+.36*heat)*(1-cool),c["heat"])
        add(rgb,i,(abs(dist)<.065)*depth*(.82+.21*e.thump)*(1-cool),c["honey"])
    # One blue breath clouds the glass. Start it on the side nearest
    # the singer, let it get up under the heat, leave a hollow centre.
    fog = abs(v+.79-(.32+.44*a["pitch"])*min(1.,a["voice"]*.78))
    mist = (fog<.076+.077*a["sigh"])*max(0.,1-a["voice"]/2.3)*(z[i]>0)
    add(rgb,i,mist*(.82+.24*side*lean),c["breath"])
    if cool>.01:
        tide = -.20+.57*np.sin(age*.57+side*(1.5 if n//16%2 else .46))+.36*bass
        front = tide-v
        add(rgb,i,(front>0)*(front<.58+.31*inhale)*cool*depth,c["air"])
        add(rgb,i,(abs(front)<.085)*depth*cool,c["glass"])
        add(rgb,i,(abs(v-.82+1.47*clap)<.18)*go*cool*depth,c["heat"])

    # The animal on the front sill. The voice widens the blue hollow,
    # each little kick shakes two reflections away from it.
    i = a["low"]
    u = a["along"][i]
    centre = .27*lean*(1-cool)+.08*np.sin(t*.31)
    radius = (.19+.17*inhale+.12*a["sigh"]+.23*cool)*f.knob["lungs"]
    dist = abs(u-centre)
    body = (dist<radius)*(z[i]>.72)
    add(rgb,i,body*(.43+.44*inhale+.21*h.shine),c["air"])
    add(rgb,i,body*(dist>radius*.59)*(.62+.38*h.level),c["breath"])
    add(rgb,i,(abs(dist-.16-1.05*k)<.19)*go*a["depth"][i],c["breath"])
    if cool:
        add(rgb,i,(np.cos(9*u-1.26*age)>.0)*cool*(.52+.45*bass),c["air"])

    # Sunlit seams at the top of the doors. After the break only the
    # foot of the window catches the falling glass.
    i = a["corners"]
    top,near,diag = y[i]>0,z[i]>0,a["diag"][i]
    tip = (x[i]*lean>0)
    add(rgb,i,top*near*(diag^tip)*(1-cool)*(.47+.45*bass),c["heat"])
    add(rgb,i,(~top)*near*(diag^tip)*(.12+.55*e.thump+.45*cool),c["air"])
    add(rgb,i,top*(~diag)*near*max(0.,1-clap)*go*.56,c["honey"])
    if cool:
        add(rgb,i,(~top)*near*(tip|diag)*cool*(.45+.48*e.crack),c["breath"])
    rgb *= s.light*(.17+.83*min(1.,s.togo/8))*(1+.29*opened)

    if age<12:
        i = a["front"]
        # The impact spreads out from one elbow. Cracks arrive first,
        # then the white pane drops away in chunks from the top down.
        r = a["r"]
        reached = r<.76+2.8*age
        still = age<1.18+.76*(1-y[i])+.86*a["delay"]
        chips = reached & still & ((a["seam"]>.42)|(a["shine"]>.53))
        rgb[i[chips]] = c["glass"]*(.64+.41*a["shine"][chips,None])
        # The last chips run down to the sill on their own trajectories.
        fall = (.44*age+.53*y[i]+.15*a["delay"]+.17*x[i])%1.
        glint = (fall<.15)*(a["shine"]>.32)*max(0.,1-age/12)*(~still)
        # The broken seal catches a last gust under the roof.
        leak = abs(y[i]-.96+.25*np.sin(3*x[i]-age*1.1))
        add(rgb,i,(leak<.16)*(age>2.7)*max(0.,1-age/12),c["air"])
        add(rgb,i,glint,c["glass"])
    rgb *= .15+.85*min(1.,3*f.energy)
