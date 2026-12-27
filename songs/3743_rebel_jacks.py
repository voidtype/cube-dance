"""Rebel XX. Steel beach jacks take the weight of a black sea. Every kick
drives in a pile, the bass drags its rust shadow, a clap tips the crosses.
The piano cuts an apricot horizon into the dark. The wave breaks on the
first two jacks, then on diagonal pairs, then the whole beach turns over
and the shadows reach from the sky to the ground."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rebel XX", "artist": "Pryda", "bpm": 126.0, "seconds": 519}
SWATCHES = {"rust": "#f04012", "steel": "#346294", "foam": "#91c5e8",
            "dawn": "#ff9541", "sun": "#ffdf9d"}
KNOBS = {"swell": Knob(1., .25, 1.6), "shadow": Knob(1., .4, 1.4)}
PADS = {"break": Pad("fire", "sun"), "invert": Pad("toggle", "rust")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    diag = cube.diagonals
    # Read the actual slope of each welded strip. The two diagonals can
    # lean independently before the complete X catches the light.
    slash = np.zeros(cube.n,bool)
    for run in cube.runs:
        if diag[run.start]:
            delta = cube.xyz[run.stop-1]-cube.xyz[run.start]
            slash[run] = np.prod(delta[abs(delta)>.02])>0
    # A short decay on the brightest steel reflections keeps overlapping
    # strikes from turning the beach into a strobe.
    return dict(after=np.zeros((cube.n,3),np.float32),hero=Hero("lead",296,744),score=Score(),x=x,y=y,z=z,
                corners=np.flatnonzero(cube.corners),diag=diag,slash=slash,
                posts=np.flatnonzero(cube.posts),floor=np.flatnonzero(cube.rails & (y<0)),
                sky=np.flatnonzero(cube.rails & (y>0)),across=abs(x)<.999,
                facing=z>.97,outer=abs(x)>1.2, clock=0.,start=0,act=0,hammer=9.,
                rock=9.,split=90.,note=9.,pitch=.5,side=1,hand=1,slot=-1,
                shade=0.,low=0.,reach=0.,keys=[],rip=0.,angle=0.)


def paint(rgb,i,col,value):
    k = np.flatnonzero(value>.014)
    rgb[i[k]] += col*value[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["after"].fill(0)
        v.update(hero=Hero("lead",296,744),clock=0.,start=0,act=0,hammer=9.,
                 rock=9.,split=90.,note=9.,pitch=.5,side=1,hand=1,slot=-1,
                 shade=0.,low=0.,reach=0.,keys=[],rip=0.,angle=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats,act=s.drops,clock=0.,slot=-1)
        if f.track and f.track.phrase:
            v["act"] = max(s.drops, sum(p.kind=="chorus" and
                (not j or f.track.phrases[j-1].kind!="chorus")
                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)))
    v["clock"] += db
    act = v["act"]
    n = e.beats-v["start"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["clock"]%1
    if getattr(f.audio,"beat_confidence",0.)<=.4:
        n = int(v["clock"])
    half = n//8%2
    scene = (n//32+max(0,act-1))%4
    beat = n+phase
    if e.snap:
        v["side"] *= -1
    v["hammer"] = 0. if e.kick or s.drop else v["hammer"]+db
    v["rock"] = 0. if e.snap else v["rock"]+db
    v["split"] = 0. if s.drop or f.pad["break"].pressed else v["split"]+db
    age,k,r = v["split"],v["hammer"],v["rock"]
    flare = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,flare)
    if f.track and f.track.phrase and f.track.phrase.kind=="down":
        go *= .3
    # Low notes cast a hard-edged shadow. Sample the three spaces between
    # kick drums, retaining the last extension until another note pushes.
    slot = int(phase*4)
    low = min(1.,max(e.rumble,f.audio.bass))
    if slot!=v["slot"]:
        v["slot"] = slot
        if slot:
            v["shade"] = low*(.55+.45*(slot!=2))
            if low>.22:
                v["rip"] += (.13+.15*low)*(1 if half else -1)
    v["angle"] += (v["rip"]-v["angle"])*(1-np.exp(-db/.12))
    v["reach"] += (v["shade"]-v["reach"])*(1-np.exp(-db/.075))
    v["low"] += (low-v["low"])*(1-np.exp(-db/.19))
    bass = v["reach"]
    # A crest reaches the beach every four bars. The next one is heavier.
    swell = (.5-.5*np.cos(beat*np.pi/8))**1.6
    tide = swell*(.67+.24*(n//16%2)+.2*bass)*f.knob["swell"]
    if age<4:
        tide = max(0.,1.28-.41*age)
    upside = bool(f.pad["invert"].active) ^ (act>=3 and (n//16%2==0) and s.storm>.45)
    way = -1 if upside else 1
    side = v["side"]
    hit = np.exp(-k/.35)
    snap = np.exp(-r/.46)
    # Steel Xs lean alternately, in pairs along the beach, then diagonally.
    i = v["corners"]
    front = v["facing"][i]
    foot = v["y"][i]*way<0
    left = v["x"][i]*side<0
    cross = v["diag"][i]
    selected = foot if scene==0 else (left==foot) if scene==1 else left if scene==2 else (left!=foot)
    lit = (v["slash"][i] == (left^bool(half))) | (snap>.4) | (flare>.3)
    near = np.where(front,1.,.37*go*foot*(flare>.4))
    socket = (~cross)&(selected | (foot & (go<.45)))&front
    paint(rgb,i,c["steel"],socket*(.36+.32*go+.21*hit))
    paint(rgb,i,c["rust"],cross*near*(.44+.47*go+.31*hit)*lit)
    paint(rgb,i,c["sun"],cross*near*selected*(.29+.49*snap+.43*flare))
    # Piles shoot out from the edges of the cross. A dark rolling band
    # knocks against them and cuts the light right out of their middles.
    i = v["posts"]
    x,y,z = v["x"][i],v["y"][i]*way,v["z"][i]
    front = z>0
    swap = (x*side<0)
    from_top = swap if scene in (1,3) else np.full(len(i),scene==2)
    dist = 1+np.where(from_top,-y,y)
    back = np.where(front,1.,.38*flare)
    load = .12+.82*bass+.33*hit
    run = np.minimum(1.98,(load+.56*flare)*f.knob["shadow"])
    cut = abs(y+1-.73*tide-.19*x)<.11+.05*swell
    steel = (dist<run)&~cut
    paint(rgb,i,c["rust"],steel*back*(.24+.57*go+.14*hit))
    foam = abs(dist-(.12+min(2.3,k*3.8)))<.19+.19*go
    paint(rgb,i,c["dawn"],foam*back*go*max(0.,1.03-k))
    # Rock the section through ninety degrees. The cold edge runs the other way.
    tilt = abs(2-dist-r*2.9)<.24+.14*snap
    paint(rgb,i,c["foam"],tilt*back*(.21+.52*go)*(swap|v["outer"][i]))
    water = abs(y+1-.76*tide-.19*x-.18)<.09+.1*(1-go)
    paint(rgb,i,c["steel"],water*back*(.6+.31*swell))
    if age<7:
        # Two forked shadows climb off the beach, meet, then shear apart.
        slope = np.where(v["outer"][i],1.,-1.)
        j = y-.82*np.sin(1.57*age+slope*x*.76)
        paint(rgb,i,c["sun"],(abs(j)<.23)*front*flare*.82)
    # Bass drags the legs towards us. The leaning black bar shears them off.
    i = v["floor" if way==1 else "sky"]
    x,z = v["x"][i],v["z"][i]
    d = np.where(v["across"][i],abs(x),abs(z))
    trench = abs(z+1-2.14*tide+.22*x)<.21
    reach = (1-d)<.17+.46*bass+.23*hit
    paint(rgb,i,c["rust"],reach*~trench*(.41+.24*go+.29*hit)*np.where(z>-.2,1.,.12))
    ridge = abs(z+1-2.14*tide+.22*x-.26)<.13
    paint(rgb,i,c["foam"],ridge*(.37+.51*go)*(z>-.5))
    # The hats pick out bright cuts in the wave on the opposite edge.
    i = v["sky" if way==1 else "floor"]
    x,z = v["x"][i],v["z"][i]
    hat = min(1.,4.2*e.air)*max(0.,1-abs(phase-.52)*5)
    cut = (np.where(v["across"][i],x,z)*(3 if half else 5)+v["angle"])%1
    paint(rgb,i,c["foam"],(cut<.32)*hat*go*.79)
    # Piano. A sustained note leaves a fine horizon. Each attack punches
    # a bright moving hole through it at a position given by pitch.
    v["note"] += db
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.135 and v["note"]>.26):
        v["hand"] *= -1
        v.update(note=0.,pitch=h.pitch)
        v["keys"] = v["keys"][-3:]+[[0.,h.pitch,v["hand"]]]
    horizon = v["facing"][i]
    reach = .27+.39*h.shine+.12*go
    paint(rgb,i,c["steel"],horizon*(abs(x)<reach)*(.49+.17*go)*(1-.83*h.shine))
    paint(rgb,i,c["dawn"],horizon*(abs(x)<reach)*(.13+.42*h.level))
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    for key in v["keys"]:
        key[0] += db
        t,p,sign = key
        at = sign*(.13+.68*p)
        ring = abs(abs(x-at)-.53*t)<.105+.025*go
        paint(rgb,i,c["sun"],ring*horizon*np.exp(-t/.45)*s.hero_light)
    v["keys"] = [a for a in v["keys"] if a[0]<2.4]
    rgb *= min(1.,.21+f.energy*3)
    # Keep the colour of overlapping shafts and cap their combined intensity.
    np.minimum(rgb,.84,out=rgb)
    tail = v["after"]
    tail *= np.exp(-db/.116)
    np.maximum(rgb,tail,out=rgb)
    tail[:] = rgb
