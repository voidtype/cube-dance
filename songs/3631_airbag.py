"""In the Face. Two blue gauges share the sill. Bass winds the needles up,
kick stripes stream under the car and a stab splits the windscreen seal.
A white airbag smacks the audience, centre first, blowing talc down the
side rails. It sags into pearl pleats until the synth punches it out again.
Next crash is a side impact, then two bags fighting across the dashboard.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"In The Face - Original Mix", "artist":"Jan Waterman, Lazy Rich", "bpm":128.0, "seconds":300}
SWATCHES = {"dash":"#007bff", "lcd":"#00cdff", "needle":"#ff4009", "bag":"#fff8ea", "fold":"#8277ab"}
KNOBS = {"pressure":Knob(1,.65,1.3), "speed":Knob(1,.35,2)}
PADS = {"deploy":Pad("fire","bag"), "redline":Pad("hold","needle")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = np.flatnonzero(z>.79)
    u,v = x[front],y[front]
    # Distance from the central seam out to each of the four corners.
    post = np.abs(u)>np.abs(v)
    edge = np.where(post, v, u)
    dial = np.where(post, 1.86+v, np.abs(u))
    road = np.flatnonzero((z<=.79)&(np.abs(x)>.79)&(np.abs(y)>.79))
    return dict(score=Score(), h=Hero("lead",295,920), front=front, u=u,v=v, post=post,
                edge=edge, dial=dial, road=road, x=x[road],y=y[road], depth=1-z[road],
                dust=cube.rng.random(len(road)).astype(np.float32),
                clock=0., travel=0., k=9., slap=9., side=1, age=99., crash=99.,
                n=0, rpm=.35, pitch=.5, note=9., mode=0, origin=0)


def put(rgb,idx,colour,power):
    j=np.flatnonzero(power>.015)
    rgb[idx[j]] += power[j,None]*colour


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(h=Hero("lead",295,920),k=9.,slap=9.,age=99.,crash=99.,note=9.,n=0,mode=0,origin=0)
    h=a["h"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for key in ("age","crash","k","slap","note","clock"):
        a[key]+=b
    if e.kick or s.drop:
        a["k"]=0.
    if e.snap:
        a["slap"]=0.
        a["side"]*=-1
    if s.drop or f.pad["deploy"].pressed:
        number=s.drops
        if s.drop and f.track and f.track.phrase:
            phrases=f.track.phrases
            number=sum(p.kind=="chorus" and (j==0 or phrases[j-1].kind!="chorus")
                       for j,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.35*s.span)
        a.update(age=0., crash=0., origin=e.beats, mode=(max(1,number)-1)%3, n=0)
    big=max(0.,min(1.,(10-a["crash"])/2))
    go=max(big,s.drive)
    count=e.beats-a["origin"]
    mirror=count//8%2
    act=count//32%3
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.19 and a["note"]>.24):
        a.update(n=a["n"]+1, note=0., pitch=h.pitch)
        if s.storm>.59 and a["age"]>(2.8 if big else 1.15):
            a["age"]=0.
    accent=np.exp(-a["note"]/.38)
    a["travel"]+=b*f.knob["speed"]*(.16+.55*go+.6*e.thump)
    target=max(e.rumble, float(f.pad["redline"].held))
    a["rpm"]+=(target-a["rpm"])*(1-np.exp(-b/.17))
    rpm=a["rpm"]
    build=min(1.,max(0.,s.togo/8))
    t=a["clock"]
    # Road markings get longer on the way to the bumper. A hard kick
    # shoots two long blue headlight beams from the rear to the front.
    i,x,y,z=a["road"],a["x"],a["y"],a["depth"]
    lane=(1.48*z+a["travel"]+.23*x*mirror)%1
    stripes=(lane<.24+.19*rpm)*(y<0)
    put(rgb,i,c["dash"],stripes*(.22+.58*go))
    beam=np.clip(1.2-abs(z-1.85+2.95*a["k"])*2.1,0,1)
    put(rgb,i,c["lcd"],beam*(y<0)*(.23+.77*go))
    hat=max(0.,1-5*abs(f.audio.beat-.5))*min(1.,e.air*3)
    put(rgb,i,c["lcd"],(y>0)*(lane<.17)*(.17*go+.74*hat))
    k=a["slap"]
    if k<1.2:
        put(rgb,i,c["needle"],(y>0)*(abs(z-1.72*k)<.38)*(.25+.7*go))
    # A dust collar flies off the cloth, thick at the leading edge.
    age=a["age"]
    if age<1.6:
        off=z-1.55*age
        put(rgb,i,c["bag"],np.clip(1.2-abs(off)*2,0,1)*(.2+.8*(a["dust"]>.42)))

    i,u,v,d=a["front"],a["u"],a["v"],a["dial"]
    post,edge=a["post"],a["edge"]
    bottom=post|(v<0)
    left=u<0
    tick=(d*5.4)%1
    val=np.where(left==bool(mirror),rpm,.72*e.thump+.28*rpm)
    reach=.41+1.91*val+.13*np.sin(t)
    lit=bottom&(d<reach)
    marks=bottom&(tick<.45)
    dash=(marks*(.24+.24*go)+lit*(.36+.31*go))
    put(rgb,i,c["dash"],dash)
    put(rgb,i,c["needle"],(abs(d-reach)<.103)*bottom*(.67+.4*e.thump))
    # Windscreen wiper on snare. Later it folds in from both sides.
    roof=~bottom
    wipe=abs(u) if count//16%2 else .5+.5*u*a["side"]
    put(rgb,i,c["lcd"],roof*(abs(wipe-.97*min(1.,1.35*k))<.21)*max(0.,1-k)*(.4+.65*go))
    put(rgb,i,c["dash"],roof*((u*4)%1<.34)*(.21+.3*go))
    piston=abs(d-2.5*a["k"])<.21
    put(rgb,i,c["lcd"],piston*bottom*go)
    rgb *= s.light*(.25+.75*build)*(1-.72*big)
    # A blunt cushion unfurls out of the middle of each bar, then sags.
    if age<6.5:
        mode=a["mode"]
        side=1 if (a["n"]//2+mirror)%2 else -1
        skew=0 if a["crash"]<3 and mode==0 else .49*side
        if mode==2:
            dist=abs(abs(edge)-.48)*1.7
        elif mode==1:
            dist=abs(edge-skew*np.where(post, -1, 1))+.22*(u*side<0)
        else:
            dist=abs(edge-skew*.63)
        fall=min(1.,max(0.,(age-.77)/3.6))
        size=(.23+.94*(1-np.exp(-age*2.8))-.81*fall)*f.knob["pressure"]
        if age>1:
            size+=.09*e.thump-.18*fall*v
        pleat=np.cos(edge*(12+4*act)+3*fall*v+4*age)
        seam=dist-size+.22*fall*pleat
        sheet=np.clip(.5-seam*17,0,1)*(1-fall**3)
        fold=np.clip(.78-.74*fall+.32*pleat-.24*dist,0,1)
        # The fabric draws into deep moving tucks, exposing the blue underneath.
        wrinkle=np.clip((age-.64)*2,0,1)
        gutter=np.clip((pleat+.65)*4,0,1)
        rgb[i]*=(1-.91*sheet[:,None])
        sheet*=1-wrinkle*(1-gutter)
        cloth=sheet*(.48+.52*fold)*(.7+.3*max(big,accent))
        put(rgb,i,c["fold"],cloth*(1-fold))
        put(rgb,i,c["bag"],cloth*(.15+fold)+sheet*(abs(seam)<.09)*.38)
    # Lead notes tear the seal open at a new position, even mid-deployment.
    aim=(a["pitch"]-.5)*1.24
    tear=abs(edge-np.where(post,aim,-aim))
    cut=(post==(a["n"]%2==0))
    scar=(tear<.055+.28*accent)*cut
    rgb[i]*=(1-.86*scar[:,None])
    put(rgb,i,c["bag"] if age>6 else c["needle"],scar*(.36+.68*accent+.28*h.level)*s.hero_light)
    if s.togo<16:
        put(rgb,i,c["bag"],(abs(edge)<.03+.056*build)*(.55+.35*h.level)*s.hero_light)
    rgb*=min(1.,.14+3*f.energy)
