"""Last tram home. A maroon saloon rocks along the front sill and rides up
the bends. Each sung syllable lights a passenger in a different window.
The wire arcs on the clap. The destination blinds flick from 71 to 74.
At 74 the sides fall open into a chequered dance floor, first underneath,
then up the walls, and finally in two decks rolling against one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Back On 74 (Tom & Jame Remix) Extended Master", "artist": "Jungle", "bpm": 130.0, "seconds": 310}
SWATCHES = {"paint":"#db0036","lamp":"#ffe69a","arc":"#2482ff","glass":"#fffbdd"}
KNOBS = {"fare":Knob(1,.6,1.45), "speed":Knob(1,.35,1.9)}
PADS = {"bell":Pad("fire","lamp"),"doors":Pad("hold","arc")}


def setup(cube):
    g=Place(cube)
    x,y,z=cube.xyz.T.astype(np.float32)
    # Unroll the sill and the two posts into one U, including the wheel wells.
    front=(z>.92)
    u=np.where(cube.posts,np.sign(x)*(2.3+y),x)
    u=np.where(cube.corners,np.sign(x)*(1+.5*(abs(x)-1+y+1.3)),u)
    u=np.where(cube.rails,x*1.05,u)
    track=np.flatnonzero(front & (cube.posts | ((y<0)&(cube.corners|(g.edge==1)))))
    edge=np.where(cube.posts,abs(x)>1.17,y> -1.16)
    # Read the actual chords of each small front panel as strokes.
    digits=[[] for j in range(5)]
    for run in cube.runs:
        if not cube.corners[run.start]:
            continue
        pts=cube.xyz[run]
        a,b,d=pts.mean(axis=0)
        if d<1.26 or b<.97:
            continue
        dx,dy,dz=pts[-1]-pts[0]
        top=abs(dx)>.15 and b>1.26
        base=abs(dx)>.15 and b<1.04
        upright=abs(dy)>.15 and (a>1.26 if a>0 else a> -1.04)
        slash=abs(dx)>.15 and abs(dy)>.15 and dx*dy>0
        j=np.arange(run.start,run.stop)
        if a<0:
            if top or slash:
                digits[0].extend(j)
        else:
            for number,lit in enumerate((upright,top or slash or base,
                                         upright or top or base,slash or base or upright),1):
                if lit:
                    digits[number].extend(j)
    # Let the stem drop below the crossbar so the four reads from the crowd.
    digits[4].extend(np.flatnonzero(cube.posts & (z>1.22) & (x>1.22) & (y>.82)))
    return dict(g=g,x=x,y=y,z=z,track=track,u=u[track],edge=edge[track],
                roof=np.flatnonzero((g.edge==10)&cube.rails),
                other=np.flatnonzero(cube.rails & ~np.isin(g.edge,[1,10])),
                run=np.where(abs(x)<abs(z),x,z), rear=np.flatnonzero(cube.posts&(z<0)),
                signs=[np.array(a,int) for a in digits],
                score=Score(),hero=Hero("voice",305,1050),t=0.,road=0.,note=99.,kick=99.,
                clap=99.,bell=99.,window=0,side=1,bass=0.,begin=0,stop=0,roll=0,door=0.)


def put(rgb,i,tone,val):
    j=np.flatnonzero(val>.012)
    rgb[i[j]]+=tone*val[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(t=0.,road=0.,note=99.,kick=99.,clap=99.,bell=99.,bass=0.,begin=0,stop=0,
                 hero=Hero("voice",305,1050),door=0.,roll=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for name in ("kick","clap","note","bell","t"):
        v[name]+=b
    if s.drop:
        v.update(begin=e.beats,road=0.,bell=0.,kick=0.,stop=s.drops)
        if f.track and getattr(f.track,"phrases",None):
            phrases=f.track.phrases
            v["stop"]=sum(p.kind=="chorus" and (j==0 or phrases[j-1].kind!="chorus")
                          for j,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span) or s.drops
    if e.kick:
        v["kick"]=0.
    if e.snap:
        v["clap"]=0.
        v["side"]*=-1
    if f.pad["bell"].pressed:
        v["bell"]=0.
    if h.note:
        w=int(h.pitch*5.99)
        v["window"]=w if w!=v["window"] else (w+1)%6
        v["note"]=0.
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.12))
    low=v["bass"]
    n=e.beats-v["begin"]
    wave=n//8%2
    side=1-2*wave
    scene=(s.scene+max(0,v["stop"]-1))%3
    open_now=max(0.,min(1.,(10-s.since)/2))
    go=max(open_now,s.drive,.45*low)
    moving=s.drops and s.storm>.62 and s.calm<3
    doors=max(float(f.pad["doors"].held),open_now,float(moving and n%16<10))
    v["door"]+=(doors-v["door"])*(1-np.exp(-b/(.08 if doors else .6)))
    fold=v["door"]
    v["road"]+=b*f.knob["speed"]*(.14+go*(.34+.23*low))*(-1 if f.reverse else 1)
    road=v["road"]
    # The saloon brakes at the stop. A short recoil is visible at each rail joint.
    brake=max(.0,min(1.,s.togo/10))
    travel=(1.55+.48*(n//16%2))*np.sin(road)*brake
    centre=travel*(1-.77*fold)+side*.14*e.thump
    i=v["track"]
    u=v["u"]
    d=u-centre
    r=abs(d)
    outer=v["edge"]
    width=(1.24+.36*low+.21*go)*f.knob["fare"]+.54*fold
    body=(r<width)&(r>.045)
    bounce=.16*e.thump*side
    cell=(d+bounce)/width*3+3
    pane=(abs(cell-np.floor(cell)-.5)<.312)&body
    # Maroon waist rail and six separate cream windows. A solo lamp moves with the voice.
    hot=(cell>=v["window"])&(cell<v["window"]+1)&body
    voice=max(h.level,np.exp(-v["note"]/.6))
    put(rgb,i,c["paint"],body*(~outer)*(.7+.31*low)*(1-.94*fold))
    put(rgb,i,c["lamp"],pane*outer*(.36+.24*go+.31*e.thump)*(1-.91*fold))
    put(rgb,i,c["glass"],hot*(.33+.76*voice))
    put(rgb,i,c["arc"],(abs(r-width)<.098)*(.56+.41*e.thump))
    # Kick rolls the two wheel hubs apart, bass stretches the axles behind them.
    i=v["other"]
    a=v["run"][i]
    rail=(v["y"][i]<0)&(abs(v["x"][i])>.97)
    wheel=abs(a-.77+1.54*min(1.,v["kick"]*1.43))
    put(rgb,i,c["lamp"],rail*(wheel<.22)*go*(v["kick"]<.86))
    put(rgb,i,c["paint"],rail*(abs(a-.19)<.18+.39*low)*(.23+.58*go))
    # The overhead wire. A blue arc runs back on one side when the collector jumps.
    j=v["roof"]
    x=v["x"][j]
    wire=v["y"][j]>1.16
    point=.74*np.sin(road)*brake
    arc=v["clap"]
    put(rgb,j,c["paint"],wire*(abs(x)<.85)*(.44+.33*go))
    put(rgb,j,c["lamp"],(~wire)*(abs(x-point)<.17+.14*low)*.83)
    put(rgb,j,c["arc"],(abs(abs(x-point)-arc*2.7)<.25)*max(0.,1-arc)*1.23)
    blue=(v["y"][i]>0)&(v["x"][i]*v["side"]>0)
    put(rgb,i,c["arc"],blue*(abs(a-1+3*arc)<.45)*(.31+.65*go))
    if arc<.72:
        j=v["track"]
        fork=(v["x"][j]*v["side"]>0)&(v["y"][j]>.18)
        zig=v["y"][j]-.74+arc*1.07+.19*v["edge"]
        put(rgb,j,c["arc"],fork*(abs(zig)<.19)*go*1.13)
    if fold>.02:
        # Each bank unfolds out of the cab and hinges another quarter turn on the next drop.
        slip=side*(.25*n+.25*min(1.,v["kick"]*3))
        lane=(u if scene==0 else abs(u) if scene==1 else u*np.where(outer,1.,-1.))
        tile=(lane*2.32+slip+outer*.5)%1
        live=fold*(abs(u)<(3.38 if scene else 2.36))
        put(rgb,v["track"],c["lamp"],live*(tile<.32)*.94)
        put(rgb,v["track"],c["paint"],live*(tile>.68))
        deck=(a*1.52-slip+(v["x"][i]>0)*.5)%1
        bank=(v["y"][i]<0) if scene==0 else (v["y"][i]>0) if scene==1 else (v["x"][i]*side>0)
        put(rgb,i,c["arc"],fold*bank*(deck<.41)*.94)
        put(rgb,i,c["lamp"],fold*bank*(deck>.76)*.73)
        if scene:
            j=v["rear"]
            put(rgb,j,c["paint"],fold*((v["y"][j]*1.6+slip)%1<.42)*.76)
    # The stop bell makes two ripples along the overhead wire.
    if v["bell"]<2:
        j=v["roof"]
        delta=abs(v["x"][j])-1.5*v["bell"]
        put(rgb,j,c["glass"],((abs(delta)<.19)|(abs(delta+.7)<.11))*.98)
    rgb*=s.light*(.22+.78*brake)*(1+.18*open_now)
    digit=4 if moving or open_now or f.pad["doors"].held else 1+(n//4%3)
    if s.togo<12:
        digit=1+min(2,int(max(0,12-s.togo)/4))
    for j in (v["signs"][0],v["signs"][digit]):
        rgb[j]+=c["lamp"]*(.66+.44*voice)*s.hero_light
    rgb*=min(1.,.15+3.6*f.energy)
