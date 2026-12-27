"""Two breaths in an unheated room. Blue-grey curls leave the front sill at
different intervals. Each syllable puts a bright, slowly unravelling core inside
one. They fall into step as the drums bring the ceiling down. At the first peak
a single silver crack tears across it, at the next it breaks into falling pieces.
In the silence afterwards two small breaths move away from the window."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Radiohead_OK Computer_01-04_Exit Music (for a Film)", "artist":"", "bpm":122.87, "seconds":264}
SWATCHES = {"cold":"#224e9c","vapour":"#679ad1","lung":"#a0dcff","silver":"#f6faff"}
KNOBS = {"breath":Knob(1,.5,1.55),"ceiling":Knob(0,-.53,.56)}
PADS = {"exhale":Pad("fire","lung"),"fracture":Pad("fire","silver")}


def setup(cube):
    a=Place(cube)
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    # Unroll each half of the window from the middle of its bottom edge.
    # Vapour can curl up the front or round the corner along the side.
    i=np.flatnonzero((z>.76)|((np.abs(x)>.76)&((y<-.75)|cube.posts)))
    w,d,e=np.abs(x[i]),y[i],z[i]
    path=np.where(w>np.abs(d),2+d,np.where(d<0,w,4-w))
    path=np.where(e<.76,2-e+np.maximum(0,d+.9),path).astype(np.float32)
    lane=a.lane[i].astype(np.float32)
    reach=np.clip((e+1.2)*.49,.12,1)
    # Irregular ice plates. The centre seam is the first one to break.
    roof=np.flatnonzero((y>.74)|cube.posts)
    u=np.abs(x[roof])+.85*(1-z[roof])
    cell=np.floor(u*4.5).astype(int)
    return dict(score=Score(fade=False),hero=Hero("voice",315,865),i=i,path=path,
                which=(x[i]>0).astype(int),reach=reach,lane=lane,grain=a.grain[i],
                ripple=(lane*3.8+4.6*path),y=d,z=e,x=x[i],clock=0.,voice=9.,
                kick=9.,snap=9.,crack=99.,pull=0.,drum=0.,low=0.,breath=0.,
                lung=np.zeros(2),phase=np.array([.14,.67]),peak=0,turn=0,
                roof=roof,rx=x[roof],ry=y[roof],rz=z[roof],seam=u,
                delay=cube.rng.random(24).astype(np.float32)[cell],
                vein=cube.diagonals[roof],fade=0.)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",315,865),kick=9.,snap=9.,crack=99.,voice=9.,
                 peak=0,pull=0.,drum=0.,fade=0.,low=0.,clock=0.,breath=0.)
        v["lung"][:]=0.
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    phrase=f.track.phrase if f.track else None
    opening=bool(phrase and phrase.kind=="intro")
    closing=bool(phrase and phrase.kind=="outro")
    if s.drop:
        v["peak"]=s.drops
        if phrase:
            v["peak"]=sum(p.kind=="chorus" for p in f.track.phrases
                          if p.time<=(f.track.elapsed or 0)+.15)
    v["crack"]=0. if s.drop or f.pad["fracture"].pressed else v["crack"]+b
    age=v["crack"]
    splinter=v["peak"]>1
    split=min(1.,max(0.,(22-age)/8))
    v["kick"]=0. if e.kick else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["clock"]+=b
    t=v["clock"]
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.44))
    low=v["low"]
    # Let the quiet guitar have room. The press needs sustained weight and
    # actual drum transients. A single plucked string cannot close the lid.
    v["drum"]*=np.exp(-b/4)
    if e.kick or e.snap:
        v["drum"]=min(1.,v["drum"]+.38)
    force=s.drive*(.34+.66*v["drum"])*min(1.,1.45*f.energy)
    strain=max(split,force,.72*e.lift)
    if closing or opening:
        strain=0.
    v["pull"]+=(strain-v["pull"])*(1-np.exp(-b/3.6))
    go=max(v["pull"],split)
    v["fade"]+=(float(closing)-v["fade"])*(1-np.exp(-b/5))
    gone=v["fade"]
    live=(.29+.71*min(1.,f.energy*3.2))*(1-.56*gone)
    build=max(0.,min(1.,1-s.togo/9))
    v["voice"]+=b
    v["lung"]*=np.exp(-b/1.45)
    if h.note or f.pad["exhale"].pressed:
        v["turn"]=1-v["turn"]
        v["lung"][v["turn"]]=1.
        v["voice"]=0.
        if f.pad["exhale"].pressed:
            v["lung"][:]=1.4
            v["phase"][:]=.14
    v["lung"][v["turn"]]=max(v["lung"][v["turn"]],h.level)
    # Phase coupling ties the two breaths together under pressure.
    sync=max(go,e.lift,split)
    phase=v["phase"]
    phase+=(.76+.93*go+.35*h.level)*b/np.array([8.7,10.2])
    phase[1]+=((phase[0]-phase[1]+.5)%1-.5)*(1-np.exp(-b*sync**2*2.2))
    phase%=1
    if s.drop:
        phase[:]=.21
    i,r,y,z=v["i"],v["path"],v["y"],v["z"]
    which=v["which"]
    pulse=v["lung"][which]*(1-sync)+np.max(v["lung"])*sync
    p=phase[which].astype(np.float32)
    stream=np.sin(np.pi*p)**1.25
    width=f.knob["breath"]*(.35+.30*stream+.155*pulse+.21*go)*(1-.41*gone)
    front=v["reach"]
    if opening:
        width*=.67
    shift=.21*np.sin(v["ripple"]-1.3*t)+.065*(v["grain"]-.5)
    aimed=.22+.64*gone+((.56 if opening else 1.13)+.86*go)*p+.28*h.pitch
    curl=r-aimed+shift
    # A thin bright edge travels outwards, breaking into filaments on the way back.
    a=np.clip(1-np.abs(curl)/width,0,1)
    lace=.59+.41*np.sin(2.9*v["ripple"]-t*.86)**2
    cloud=a**.64*(.38+.58*stream+.47*pulse)*lace
    ghost=np.clip(1-np.abs(curl+.64)/(.42+.35*go),0,1)
    floor=np.clip((1.12+go*.42-r)*3,0,1)*(.36+.18*low)
    floor*=np.clip((r-.23-.13*np.sin(t*.47))*6,0,1)
    fog=(floor+ghost*.53+cloud*.43)*front
    # The bass squeezes the vapour against a slanted black ceiling.
    lid=.98-.83*go-.22*low*go+.12*v["x"]*np.sin(t*.38)+f.knob["ceiling"]
    lid+=1.84*split
    cap=lid-y
    under=np.clip(cap*24,0,1)
    plume=np.clip((.18+go*1.16+low*.43-y+shift)*3,0,1)*(r>1.03)
    plume*=go*(.37+.41*low)*(.4+.6*lace)
    # Black seams between rolling banks make the direction of flow legible.
    folds=np.sin(r*6.3-t*(.74+go)+shift*2.2)
    plume*=np.clip(1.24+folds*1.83,0,1)
    fog+=plume*front
    # Kick rolls up both sides from the sill. The snare shears a curl off the top.
    k=v["kick"]
    wave=r-(.45+k*1.78)
    roll=np.clip(1-np.abs(wave)/.53,0,1)*max(0.,1-k*.54)*(.17+.83*go)
    snap=v["snap"]
    gust=np.clip(1-np.abs(cap-.21-1.52*snap+shift*.55)/.32,0,1)
    gust*=max(0.,1-snap*.83)*(.12+.83*go)
    ice=(np.abs(cap)<.086+.07*e.thump)&(r>1.04)
    breath=(cloud*.82+roll+.56*gust)*front*under
    silver=(a**2*pulse*.94+gust*.62+ice*go*.81)*front
    rgb[i]=c["cold"]*(fog*under)[:,None]+c["vapour"]*breath[:,None]
    rgb[i]+=c["lung"]*(silver*under)[:,None]
    if opening or closing:
        rgb[i]*=np.clip((1.46+.93*gone-r)*5,0,1)[:,None]
    if split:
        rgb[i]*=(1-.87*split*(r>2.69))[:,None]
    # Cold rim around the lowering lid. In the build the two streams meet it together.
    j=v["roof"]
    x,y,z=v["rx"],v["ry"],v["rz"]
    line=.98-.83*go-.22*low*go+.12*x*np.sin(t*.38)+f.knob["ceiling"]
    wet=np.abs(y-line)
    weight=np.where(z>.73,1.,.35).astype(np.float32)
    rgb[j]+=c["vapour"]*((wet<.12+.12*e.crack)*go*(np.abs(x)>.76)*(1-split)*weight)[:,None]
    rgb*=live*(1-.77*build)
    if split>0:
        # First break from the centre out, the return from both corners in.
        u=v["seam"]
        cracks=np.abs(np.abs(x)-.98)+.86*(1-z) if splinter else u
        end=cracks+.68*(1-y)
        gap=.14+age*1.64-end
        show=(gap>0)&(y>.73)&(z>-.12)
        pieces=v["delay"]
        fracture=.53+.41*np.sin(6.8*u-1.21*t+pieces*2.8)
        slide=(age*.39+pieces*.55)%1
        if splinter:
            show &= (slide<.56)
        else:
            show &= (fracture>.33)|(age<2.)
        rgb[j]+=c["silver"]*(show*weight*split*(.53+.38*fracture))[:,None]
        rgb[j]+=c["lung"]*((np.abs(gap)<.32)*weight*split)[:,None]
        # The frame catches the shards, long on the downbeat, fine on the snare.
        bottom=1.-2.32*slide**2
        shard=(np.abs(y-bottom)<.112+.155*e.thump)&(np.abs(x)>.74)
        frost=(v["vein"] & (y>0) & (z>0)) | (shard & (z>-.5))
        rgb[j]+=c["silver"]*(frost*weight*split*(.46+.48*e.crack))[:,None]
