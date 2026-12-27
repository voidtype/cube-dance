"""U Turn. A moss sock grows down the front left leg, a new rib with each kick.
Two bone needles click together overhead. Each synth attack turns the yarn back
one stitch sooner until an oatmeal heel cups the corner. On the first drop the
sock takes a hard right along the floor. The second knits both feet toe to toe,
the third sends a single long stocking up the opposite post and over the top."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"U Turn - Original Mix", "artist":"James Njie", "bpm":128.0, "seconds":572}
SWATCHES = {"moss":"#75b516", "purl":"#079353", "oat":"#ffbf66", "bone":"#fff4d8"}
KNOBS = {"Gauge":Knob(1,.65,1.5), "Heel":Knob(1,.5,1.5)}
PADS = {"Turn":Pad("fire","oat"), "Pair":Pad("hold","moss")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = cube.posts
    cross = cube.rails & (abs(x)<abs(z))
    side = cube.rails & ~cross
    # Distance around each four-sided truss, for alternating knit and purl.
    q = np.where(post,abs(x),abs(y))>.90
    r = np.where(cross | post,abs(z),abs(x))>.90
    lane = np.where(q, np.where(r,0,1),np.where(r,3,2)).astype(np.float32)
    return dict(score=Score(), hero=Hero("lead",334,785), x=x,y=y,z=z,
                lane=lane, post=post, side=side, cross=cross,
                trim=cube.corners, diag=cube.diagonals, front=z>0,
                strength=np.where(z>0,1,.21).astype(np.float32),
                t=0., wool=0., pull=0., row=0, pitch=.45, needle=9., kick=9.,
                click=9., flip=1, start=0, turn=99., act=0)


def dye(rgb,tone,a):
    j=np.flatnonzero(a>.008)
    rgb[j]+=a[j,None]*tone


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",334,785), wool=0.,pull=0.,row=0,kick=9.,
                 click=9.,needle=9.,start=0,turn=99.,act=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    v["turn"]+=b
    if s.drop or f.pad["Turn"].pressed:
        v.update(turn=0.,start=e.beats,row=0,act=s.drops or 1)
        if s.drop and f.track and f.track.phrase:
            v["act"]=sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                         for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)) or s.drops
    n=e.beats-v["start"]
    age=v["turn"]
    cast=max(0.,min(1.,(12-age)/3))
    go=max(s.drive,cast)
    act=(n//32)%4
    pair=f.pad["Pair"].held or (v["act"]==2 and age<32) or (n>=32 and n//16%2 and go>.4)
    backwards=(v["act"]==3 and age<32)
    hand=1 if age<16 or n//8%2==0 else -1
    if backwards:
        hand=-1
    x,y,z=hand*v["x"],v["y"],v["z"]
    post,side,cross,front=v["post"],v["side"],v["cross"],v["front"]
    lane,trim=v["lane"],v["trim"]
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    if e.snap:
        v["flip"]*=-1
        v["click"]=0.
    else:
        v["click"]+=b
    if e.kick or s.drop:
        v["pull"]+=1 if act!=2 else 2
    v["wool"]+=(v["pull"]-v["wool"])*(1-np.exp(-b/.17))
    v["needle"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["needle"]>.27) or age==0:
        v.update(needle=0.,pitch=h.pitch,row=v["row"]+1)
    row=v["row"]
    tip=v["needle"]
    low=e.rumble
    power=v["strength"]*(.48+.39*go+.16*cast)
    tension=np.clip(1-s.togo/24,0,1)
    # The cuff descends in stepped courses. The front right leg is a return
    # thread, growing upwards in the later sections.
    phase=v["wool"]+.24*v["t"]+.7*e.air
    gauge=(5,4,6,3)[act]*f.knob["Gauge"]
    down=(1-y)*.5
    up=1-down
    length=min(1.,.23+s.opened*.055+.6*tension+cast)
    runs=np.where(x<0,down,up if backwards or act==1 else down)
    reach=np.where(x<0,length,1 if pair else .13+.38*low*go)
    if backwards:
        reach=np.where(x>0,np.clip(age*.55-1,0,1),1.)
    live=post & (runs<reach) & (front | ((go>.45) & (x<0)))
    stitch=runs*(2*gauge)+.07*lane-phase*np.sign(-x)
    ribs=abs(stitch-np.rint(stitch))
    width=.158+.11*low+.04*cast
    dye(rgb,c["moss"],live*(ribs<width)*power*(.74+.36*low))
    dye(rgb,c["purl"],live*(ribs>width)*front*(ribs<width+.082)*power)
    # The rib pulled by the kick is solid right round the tube.
    k=v["kick"]
    bolt=abs(runs-(.11+1.22*k))
    dye(rgb,c["oat"],(bolt<.12)*post*front*power*.67*go*(k<.84))
    # A pair of crossed needles. The clap closes them, the hats catch their points.
    d=v["flip"]*x*np.where(lane<2,1.,-1.)
    point=.61-1.08*min(1.,v["click"]*2.6)
    glint=np.maximum(0.,1-abs(f.audio.beat-.5)*4)*e.air
    top=cross & (y>0)
    dye(rgb,c["oat"],top*(d>point)*(d<point+.53)*power*(.53+.5*e.crack))
    dye(rgb,c["bone"],top*(abs(d-point)<.11)*power*(.65+.6*glint))
    # On the sides two banks of held loops. Pick them up on the offbeat.
    bight=(abs(z)*4.5+.12*lane-.27*phase)
    held=side & (abs(bight-np.rint(bight))<.135+.09*low)
    dye(rgb,c["purl"],held*(y<0)*(front | (x<0))*(.32+.48*low)*go)
    dye(rgb,c["moss"],held*(y>0)*(.29+.66*glint)*go*(front | pair | (x>0)))
    # The instep draws a right angle and races for the toe. After the
    # turn, continue in stripes, then unravel from the toe on alternate bars.
    floor=cross & (y<0)
    along=(1+x)*.5 if not pair else (1-abs(x))*.5
    toe=min(1.,age*.67) if age<12 else .25+.62*low+.19*e.thump
    if age>=12 and act==3:
        toe=1-.84*(n%8)/8
    sock=floor & front & (along<toe) & ((n>=16) | (age<12) | (along<.26))
    feet=along*(gauge+2)+lane*.072-phase*(1.35 if age<16 else .65)
    knit=abs(feet-np.rint(feet))
    dye(rgb,c["moss"],sock*(knit<width+.08)*power*(.38+.62*go))
    dye(rgb,c["oat"],sock*(knit>=width+.08)*(knit<width+.18)*power*go)
    dye(rgb,c["bone"],floor*(abs(along-toe)<.10)*cast*power)
    if backwards:
        dye(rgb,c["moss"],top*(knit<.29)*(age>3)*power)
    pockets=trim & front & ((x<0) | pair | (age<12))
    dye(rgb,c["purl"],pockets*(y>0)*v["diag"]*go*power)
    dye(rgb,c["oat"],pockets*(y<0)*(v["diag"] | (age<10))*go*power)
    rgb*=s.light*(.26+.74*min(1.,max(0.,s.togo/8)))*(1-.23*h.shine)
    # Short rows fold back across the heel, up the leg then out over the foot.
    # Each note swaps the working needle, even on repeated pitches.
    leg=post | (trim & (y<0))
    span=(.77-.087*(row%6)+.19*v["pitch"])*(1-.35*tension)*f.knob["Heel"]
    travel=min(1.,tip*2.9)
    distance=np.where(leg,y+1,1+(x if not pair else -abs(x)))
    active=front & ((leg & ((x<0)|pair)) | floor)
    half=np.where(leg,1,-1)*(1-2*(row%2))
    end=span*(.88-1.76*travel)
    needle=abs(distance*half-end)
    glow=max(h.level,np.exp(-tip/.48),cast*.65)
    dye(rgb,c["oat"],active*(distance<span)*(distance*half>end)*(.42+.30*glow)*s.hero_light)
    dye(rgb,c["bone"],active*(needle<.14)*(.37+.43*glow)*s.hero_light)
    rgb*=min(1.,.22+3*f.energy)
