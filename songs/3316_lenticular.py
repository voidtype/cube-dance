"""Windowlicker. A dodgy lenticular portrait on a car window. A pair of green
eyes looks one way while pearl teeth smile the other. Each vocal cut displaces
one strip of the portrait. The bass winds down the glass, leaving just the smile.
At the drop the window bursts and the portrait wears its own reflection upside
down. As the edits get denser the rows of teeth start trading places."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Windowlicker","artist":"Aphex Twin","bpm":122.35,"seconds":368}
SWATCHES = {"glass":"#008866","iris":"#47ff18","enamel":"#e5ffdd",
            "ghost":"#692aff","glint":"#72ffab"}
KNOBS = {"grimace":Knob(1,.5,1.42),"offset":Knob(1,0,2.2)}
PADS = {"wink":Pad("hold","iris"),"invert":Pad("toggle","ghost")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    f=np.flatnonzero(z>.755)
    side=np.flatnonzero(abs(z)<=.755)
    rear=np.flatnonzero(z<-.755)
    # A horseshoe-shaped row of teeth from the left cheek to the right.
    # Print two images on the outer and inner strips of each beam.
    u=np.where(abs(y[f])>=abs(x[f]),x[f],np.sign(x[f])*(2+y[f]))
    u=np.where(y[f]>.752,np.where(x[f]>0,4.,-4.),u).astype(np.float32)
    outer=z[f]>.945
    return dict(score=Score(),hero=Hero("voice",285,705),face=f,side=side,rear=rear,
                u=u,outer=outer,x=x[f],y=y[f],z=z[side],ax=x[side],ay=y[side],
                rx=x[rear],ry=y[rear],diagonal=cube.diagonals[f],joint=cube.corners[f],
                panes=np.floor((y[f]+1)*5).astype(int).clip(0,9),
                shard=cube.rng.random(len(side)).astype(np.float32),
                cuts=np.zeros(10,np.float32),t=0.,start=0,gaze=0.,want=0.,kick=9.,
                snap=9.,note=9.,pitch=.5,flip=1,lips=0.,bass=0.,chops=0,wind=0.,speed=0.)


def bar(d,w):
    return np.clip(.5+(w-abs(d))*35,0,1)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,705),t=0.,start=0,gaze=0.,want=0.,kick=9.,snap=9.,
                 note=9.,pitch=.5,flip=1,lips=0.,bass=0.,chops=0,wind=0.,speed=0.)
        v["cuts"].fill(0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,chops=0,flip=1)
        v["cuts"].fill(0)
    count=e.beats-v["start"]
    act=(s.scene+2*bool(s.drops))%4
    cross=count//8%2
    skip=count//16%2
    crash=min(1.,max(0.,(12-s.since)/4))
    go=max(s.drive,crash)
    after=bool(s.drops and s.calm<6)
    v["t"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["note"]+=b
    if e.snap:
        v["flip"]*=-1
    # The voice shifts a single slat of the image instantaneously. A change
    # of vowel in a continuous word still makes a new cut.
    cuts=v["cuts"]
    cuts*=np.exp(-b/(.52 if skip else .91))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.145 and v["note"]>.22):
        v["chops"]+=1
        v.update(pitch=h.pitch,note=0.,want=1.75*(h.pitch-.5))
        j=int(7*h.pitch+v["chops"]*3)%10
        cuts[j]=v["flip"]
        if after or act==3:
            cuts[9-j]=-v["flip"]
        v["speed"]+=.19+.25*h.pitch
    k,r,t=v["kick"],v["snap"],v["t"]
    low=min(1.,max(e.rumble,f.audio.bass))
    v["bass"]+=(low-v["bass"])*(1-np.exp(-b/.14))
    v["gaze"]+=(v["want"]-v["gaze"])*(1-np.exp(-b/.074))
    v["lips"]+=(h.level-v["lips"])*(1-np.exp(-b/.13))
    v["speed"]*=np.exp(-b/.31)
    v["wind"]+=b*(v["speed"]*4+go*.18)
    bass,gaze=v["bass"],v["gaze"]
    kick=max(0.,1-k*1.24)**2
    slap=max(0.,1-r*1.54)
    voice=np.exp(-v["note"]/.32)
    fwd=v["face"]
    x,y,u=v["x"],v["y"],v["u"]
    outer=v["outer"]
    print_a=np.zeros((len(x),3),np.float32)
    def ink(key,q):
        for j in range(3):
            print_a[:,j]+=q*c[key][j]

    # The glass slides independently of the picture. Two staggered edges
    # of the pane are visible in the posts. Kick hits the rubber stops.
    line=.71-1.32*bass+.17*np.sin(1.3*t)+.18*x*v["flip"]
    off=cuts[v["panes"]]*f.knob["offset"]
    post=abs(x)>.77
    slip=y-line+.15*off
    ink("glass",post*bar(slip,.15+.085*go)*(.55+.38*go))
    ink("glint",post*bar(slip-.16,.041)*(.23+.55*bass))
    stamp=abs(u)-.92-1.28*min(1.,k*1.54)
    ink("iris",bar(stamp,.24+.23*kick)*max(0.,1-k)*(.39+.61*go))
    # Rim of the car window, reflected in diagonal strips at the back.
    i=v["rear"]
    reflection=v["ry"]+.48*v["rx"]+.18*np.sin(t*.82)
    rgb[i]+=c["glass"]*(bar(reflection-.54+bass,.166)*(.21+.3*go))[:,None]

    # An eyelid slams across one eye with each snare. The two pupils
    # skate together or go cross-eyed. In the break they look for the teeth.
    eye=(y>.752)&(abs(x)<.79)
    aim=.41+.11*slap+.055*np.sin(t*.77)
    pupils=abs(x)-aim-.21*gaze*(1 if cross else np.sign(x))
    lids=np.where(x*v["flip"]>0,1-slap,1.)
    if f.pad["wink"].held:
        lids=np.where(x>0,0.,lids)
    iris=bar(pupils,.257+.056*voice)*eye*lids
    pupil=bar(pupils,.081+.017*bass)
    ink("ghost",bar(pupils,.32)*eye*(1-pupil)*~outer*lids*(.35+.48*h.level))
    ink("iris",iris*(1-pupil)*(.79+.34*h.level))
    ink("enamel",eye*bar(pupils-.122,.033)*lids)
    ink("ghost",eye*(x*v["flip"]>0)*bar(abs(x)-.48,.4)*slap)
    ink("glint",v["diagonal"]*(y>0)*(.14+.74*slap)*go)

    # The grin. Each alternating strip carries a slightly different face.
    # Let it stretch up the cheeks, then rip the copies out of alignment.
    lean=(.13*np.sin(t*1.4)+.23*gaze+.23*v["flip"]*slap)
    reach=(.64+.44*go+.56*v["lips"]+.46*bass+.22*kick)*f.knob["grimace"]
    if not s.drops:
        reach*=.46+.54*min(1.,t/31)
    elif act==0:
        reach+=.52*slap
    reach=min(2.66,reach+.68*crash)
    shift=(.058+.17*voice+.15*slap)*f.knob["offset"]
    section=u-lean+off*.29+np.where(outer,shift,-shift)
    if act==1:
        section+=.19*np.sin(3*u+t*2.7)
    if after and act in (2,3):
        section+=np.sign(u)*.22*np.sin(4*t+u*5)
    freq=(3.,4.,3.5,4.5)[act]
    tooth=section*freq
    if skip:
        tooth+=v["wind"]*np.where(outer,1.,-1.)
    block=bar(tooth-np.rint(tooth),.285 if not crash else .319)
    grin=bar(u-lean,reach)*block
    # On the way out, the chopping leaves missing teeth. New syllables
    # hand the gaps to their neighbours, starting on alternate sides.
    if after and not crash and act in (1,3):
        missing=(np.rint(tooth).astype(int)+v["chops"])%4==0
        grin*=~missing
    flip=bool(f.pad["invert"].active) ^ bool(after and cross)
    visible=outer if not flip else ~outer
    ink("ghost",grin*~visible*(.45+.41*go))
    ink("enamel",grin*visible*(.46+.27*go+.21*kick+.28*crash))
    # A pitch-addressed incisor cuts through both prints. Hard attacks
    # on the same pitch jump from one side of the mouth to the other.
    pick=(.12+.75*v["pitch"])*reach*(-1 if v["chops"]%2 else 1)
    incisor=bar(u-pick,.145+.12*voice)*(.2+.8*max(voice,h.level))
    print_a*=(1-incisor)[:,None]
    ink("iris",incisor*1.22)
    ink("glint",post*bar(abs(off)-.79,.28)*.78)
    # Each snare splits two reflections along the depth rails. The drop
    # fires all four shards forward. The inverted mouth sticks in the roof.
    i,z=v["side"],v["z"]
    which=v["ay"]*v["ax"]*v["flip"]>0
    blade=bar(z+.68-1.45*min(1.,r*1.51),.29+.11*go)*which*min(1.,max(0.,1.3-r))
    rgb[i]+=c["ghost"]*(blade*(.34+.65*go))[:,None]
    recoil=bar(z-.72+1.55*min(1.,k*1.25),.32)*~which*max(0.,1-k)
    rgb[i]+=c["iris"]*(recoil*go)[:,None]
    if crash:
        shard=bar(z+.86-1.74*(s.since%2)/2+.16*v["shard"],.48)
        rgb[i]+=c["glint"]*(shard*crash)[:,None]
        ink("iris",v["joint"]*~v["diagonal"]*.92*crash)
        ink("ghost",post*bar(y,.61)*~visible*crash)
    if after:
        inverted=abs(x)*4.5-.61*v["wind"]
        ink("enamel",eye*bar(inverted-np.rint(inverted),.25)*~visible*(.84 if crash else .45))
    rgb[fwd]=print_a
    rgb*=min(1.,.22+3.4*f.energy)*s.light*(.12+.88*min(1.,max(0.,s.togo/8)))
