"""On the coast road the traveller's lantern stops and starts. Behind it a hole
in the blue sea fret pads along, one green eye opening on every sung note.
The light wheels round at the drop. Now the eye fills the front of the cube,
and the dog walks ahead. Kick footprints spread into pools, snares whip up
the reeds and the lamp shines through them, following the eye to dry land."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Everywhere I Go - Remix", "artist":"Sci-Clone", "bpm":172.74, "seconds":472}
SWATCHES = {"marsh":"#005688","fret":"#009e99","iris":"#43ff35","glint":"#dbffac","lamp":"#ff800d"}
KNOBS = {"stride":Knob(1.,.42,1.85), "pupil":Knob(1.,.28,1.85)}
PADS = {"howl":Pad("fire","iris"), "halt":Pad("hold","lamp")}


def setup(cube):
    g=Place(cube)
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    arch=np.flatnonzero((z>.77)&(y>-.81))
    floor=np.flatnonzero((y<-.78)&(~cube.posts))
    shore=np.flatnonzero(cube.posts | (cube.rails & (y>0)))
    # Signed distance along the upper arch from the centre of the brow.
    a,b=x[arch],y[arch]
    u=np.where(cube.corners[arch],np.sign(a)*(1+abs(a)-b),np.where(b>.81,a,(2-b)*np.sign(a)))
    # Extend the front road round both near corners.
    xx,zz=x[floor],z[floor]
    road=np.where(zz>.8,xx,np.sign(xx)*(2-zz))
    return dict(hero=Hero("voice",310,890),score=Score(),arch=arch,floor=floor,shore=shore,
                u=u,road=road,x=x,y=y,z=z,fur=g.lane[arch].astype(np.float32),
                reed=g.lane[shore].astype(np.float32),grain=g.grain[shore],
                clock=0.,step=0.,speed=0.,kick=9.,whip=9.,
                bank=1,voice=9.,pitch=.5,look=0.,pools=[],lead=0.,lamp=0.,
                eye=-1.55,start=0,low=0.,howl=0.,wind=0.,charge=0.)


def put(rgb,i,tone,a):
    q=np.flatnonzero(a>.005)
    if q.size:
        j=i[q]
        val=a[q].astype(np.float32)
        for k in range(3):
            rgb[j,k]+=val*tone[k]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,890),clock=0.,step=0.,speed=0.,kick=9.,whip=9.,
                 bank=1,voice=9.,pitch=.5,look=0.,pools=[],lead=0.,lamp=0.,eye=-1.55,start=0,
                 low=0.,howl=0.,wind=0.,charge=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    b,e=f.dt/s.span,s.ear
    v["clock"]+=b
    t=v["clock"]
    if s.drop:
        v.update(start=e.beats,step=0.,bank=1)
    guide=bool(s.drops)
    if f.track and f.track.phrases:
        guide=guide or any(p.kind=="chorus" and p.time<=(f.track.elapsed or 0) for p in f.track.phrases)
    n=e.beats-v["start"]
    turn=n//8%2
    echo=n//16%2
    act=s.scene%4
    flashover=max(0.,min(1.,(11-s.since)/3))
    go=max(s.drive,flashover)
    v["lead"]+=(float(guide)-v["lead"])*(1-np.exp(-b/.52))
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.19))
    v["charge"]+=(go-v["charge"])*(1-np.exp(-b/6))
    bass=v["low"]
    run=v["charge"]**3
    v["howl"]=1. if f.pad["howl"].pressed else v["howl"]*np.exp(-b/2.4)
    v["voice"]+=b
    if h.note or f.pad["howl"].pressed:
        v.update(pitch=h.pitch, voice=0., look=-1. if v["look"]>0 else 1.)
    sung=max(h.level,np.exp(-v["voice"]/.66),v["howl"])
    v["whip"]=0. if e.snap else v["whip"]+b
    if e.snap:
        v["bank"]*=-1
    v["kick"]+=b
    if e.kick or s.drop:
        v["kick"]=0.
        v["pools"]=v["pools"][-2:]+[[0.,v["lamp"]]]
    # Contact, glide, stop. A moment without a step stops both figures.
    halt=f.pad["halt"].held
    if not halt:
        v["speed"]+=(max(e.thump,.49*e.crack,.31*sung)-v["speed"])*(1-np.exp(-b/.18))
        v["step"]+=b*v["speed"]*(.49+.69*go+.39*run)*f.knob["stride"]
        step=v["step"]
        lead=v["lead"]
        lag=.91*(2*lead-1)
        # They exchange places, going opposite ways for two beats.
        target=.80*np.sin(step)
        ahead=np.sin(step+lag)
        if guide and act==2:
            ahead=np.tanh(2.7*ahead)
        if s.since<2:
            ahead=(1-s.since*.5)*np.cos(s.since*np.pi)+s.since*.5*ahead
        v["lamp"]+=(target-v["lamp"])*(1-np.exp(-b/.21))
        v["eye"]+=(ahead*(1.72-.65*lead+.55*echo)-v["eye"])*(1-np.exp(-b/.26))
    lamp,eye=v["lamp"],v["eye"]
    v["wind"]+=b*(.23+.44*go+.38*bass)
    # The tide runs horizontally across the uprights. A bass note folds
    # the bank of fog over itself. The snare blows the reeds flat in it.
    j=v["shore"]
    x,y,z=v["x"][j],v["y"][j],v["z"][j]
    lane=v["reed"]
    close=np.where(z>.73,1.,.064+.10*go+.28*flashover)
    drift=.22*np.sin(2.8*x+v["wind"])+.13*np.sin(4*z-.7*v["wind"])
    shore=y+.36-drift-.77*bass+.23*(lane-.5)
    if act==3 and guide:
        shore=abs(y)-.25-.28*bass+drift
    fog=np.clip(1.19-abs(shore)/(.245+.125*bass+.12*flashover),0,1)
    put(rgb,j,c["marsh"],fog*close*(.81+.46*go))
    blade=abs(shore+.25*np.sin(5*lane+v["wind"]))
    reeds=(blade<.116+.062*run)*(.32+.27*bass)
    put(rgb,j,c["fret"],reeds*close)
    w=v["whip"]
    if w<1.:
        lash=y*v["bank"]*np.sign(x)+.92-2.34*w+.33*(lane-.5)
        put(rgb,j,c["fret"],(abs(lash)<.23+.076*go)*close*(.52+.39*go))
        put(rgb,j,c["glint"],(abs(lash)<.052)*close*.42)
    hat=min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.5)*5)
    spray=(v["grain"]>.87)&(y>.72)&((x>0)==bool(turn))
    put(rgb,j,c["glint"],spray*hat*(.27+.38*run))
    # Along the floor the kicks stamp a print. Concentric crests split
    # away from each foot and pass through the lamp's moving reflection.
    i=v["floor"]
    road=v["road"]
    d=abs(road-lamp)
    lit=np.clip(1-d/(.42+.36*bass),0,1)
    put(rgb,i,c["marsh"],lit*(.66+.63*go))
    for pool in v["pools"]:
        pool[0]+=b
        age,at=pool
        gap=abs(road-at)-1.86*age
        crest=np.clip(1.3-abs(gap)/.183,0,1)+.43*(abs(gap+.45)<.069)
        put(rgb,i,c["fret"],crest*(.48+.53*go)*max(0.,1-age/1.58))
    v["pools"]=[p for p in v["pools"] if p[0]<1.58]
    # Clear the mist around the flame so its amber survives the water.
    rgb[i]*=np.clip((d-.125)*6,.045,1.)[:,None]
    # Lamp flame and the long beam as the traveller looks around.
    beam=abs(road-lamp+.36*np.cos(v["step"]))
    put(rgb,i,c["lamp"],np.clip(1-beam/(.29+.54*flashover),0,1)*(.27+.32*e.thump))
    put(rgb,i,c["lamp"],np.clip((.155+.074*e.thump-d)*22,0,1))
    put(rgb,i,c["glint"],(d<.039)*.41)
    # Luminous mist makes the unlit silhouette legible. Long ragged
    # guard hairs stop it reading as a rectangular hole.
    i,u=v["arch"],v["u"]
    fur=v["fur"]
    distance=abs(u-eye)
    size=.42+.25*v["lead"]+.097*run+.51*flashover+.27*v["howl"]
    radius=size*(1+.18*sung)
    coat=distance-radius-.16-.26*fur-.09*np.sin(6*fur+v["wind"])
    haze=np.clip(1-abs(coat-.17)/(.32+.105*go),0,1)
    put(rgb,i,c["fret"],haze*(.33+.28*go+.27*flashover))
    rgb[i]*=np.clip(.13+4*coat,.04,1)[:,None]
    # Snout picks up the scent of the lamp on alternate steps.
    nose=abs(u-eye-np.sign(np.cos(v["step"]))*(radius+.37))
    put(rgb,i,c["marsh"],(nose<.122)*(.5+.59*e.thump))
    rgb*=s.light*(.16+.84*min(1.,s.togo/8))*(1+.25*flashover)
    # A single saucer eye with a travelling slit pupil and one catchlight.
    # Syllables shift the gaze and the iris closes to a hair on the snare.
    blink=1-.61*e.crack*(1-flashover)*(1-.84*sung)
    pupil=eye+radius*(.30*(v["pitch"]-.5)+v["look"]*.12*sung)
    line=abs(u-pupil)
    hole=radius*(.22+.12*(1-sung))*f.knob["pupil"]
    rgb[i]*=np.clip((line-hole)*25,0,1)[:,None]
    iris=np.clip((radius-distance)*18,0,1)*np.clip((line-hole)*27,0,1)
    rim=np.clip(1.45-abs(distance-radius+.032)*16,0,1)
    fleck=abs(u-pupil-hole-.079)<.052+.028*sung
    put(rgb,i,c["iris"],(iris*(.34+.43*sung+.18*go)*blink+rim*.49)*s.hero_light)
    put(rgb,i,c["glint"],fleck*iris*(.51+.4*sung)*s.hero_light)
    rgb*=min(1.,.24+3.3*f.energy)
