"""Dead Sea. The water leaves a succession of salt ledges climbing round the doorway.
A clear tone gilds one ledge at a time. The bass tips the whole lake, kick sends a bore
up both banks and snare knocks chips off into the air. When the drop comes the ledges
break loose and float upwards, the second time from an upside-down sea."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Dead Sea", "artist": "Mohican Sun", "bpm": 174.0, "seconds": 268}
SWATCHES = {"deep":"#063ba4", "lake":"#00cdb6", "salt":"#fff4d6", "ochre":"#ff7734"}
KNOBS = {"tide":Knob(1,.3,1.65), "crystals":Knob(1,.45,1.5)}
PADS = {"heave":Pad("fire","salt"), "invert":Pad("toggle","lake")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Unfold two banks. From the floor centre to the crown is four half edges.
    side = np.maximum(np.abs(x),np.abs(y))
    u = np.where(np.abs(x)>np.abs(y), 2+y/side,
                 np.where(y<0, np.abs(x)/side, 4-np.abs(x)/side))
    banks = np.flatnonzero((np.abs(z)>.72) & (side>.72))
    cut = np.flatnonzero(np.abs(z)<=.72)
    return dict(score=Score(), hero=Hero("voice",305,660), u=u[banks], i=banks,
                sign=np.sign(x[banks]), front=z[banks]>0, lane=side[banks]>.92,
                cut=cut, depth=z[cut], upper=y[cut]>0, dust=cube.rng.random(len(banks)),
                t=0., flow=0., kick=9., snap=9., age=99., lean=0., note=0, light=np.zeros(9),
                drop=0, start=0, side=1, since=9., pitch=.5)


def draw(rgb,i,c,a):
    j=np.flatnonzero(a>.007)
    rgb[i[j]] += c*a[j,None].astype(np.float32)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",305,660),kick=9.,snap=9.,age=99.,start=0,drop=0,
                 lean=0.,since=9.,flow=0.)
        v["light"].fill(0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,flow=0.)
        if f.track and f.track.phrases:
            v["drop"]=sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                          for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1) or s.drops
    n=e.beats-v["start"]
    act=(s.scene+v["drop"])%4
    v["age"]=0. if s.drop or f.pad["heave"].pressed else v["age"]+b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["side"]*=-1
    v["t"]+=b
    t,age,k,a=v["t"],v["age"],v["kick"],v["snap"]
    flood=max(0.,min(1.,(10-age)/2))
    go=max(s.drive,flood)
    busy=min(1.,.22+.78*go)
    v["lean"]+=(e.rumble-v["lean"])*(1-np.exp(-b/.32))
    bass=v["lean"]
    v["flow"]+=b*(.04+go*(.13+.23*bass)+.34*flood)
    i,sg,front=v["i"],v["sign"],v["front"]
    invert=bool(v["drop"] and v["drop"]%2==0) ^ f.pad["invert"].active
    u=4-v["u"] if invert else v["u"]
    # A falling water table. The two ends of the lake slosh in opposite directions.
    lift=min(1.,max(0.,(32-s.togo)/32))
    tilt=(.12+.52*bass)*np.sin(t*np.pi/(4 if act==2 else 8))*f.knob["tide"]
    level=1.46+.32*np.sin(.32*t)+sg*tilt-.88*lift+.42*flood
    level+=.26*np.sin(2.6*t+sg)*go-.29*(~front)
    d=level-u
    echo=(sg==v['side']) & (go>.48) & (v['lane'] | (flood>.4))
    depth=np.where(front,1.,.36*echo).astype(np.float32)
    # Dark deep water in ribbons. The gap between them widens on the backbeat.
    ripple=np.sin(9*u+sg*.7-3*v["flow"]+1.3*v["lane"])
    wet=(d>0)&((ripple>.34+.38*e.crack)|(d<.22))
    draw(rgb,i,c["deep"],wet*depth*(.56+.36*bass))
    draw(rgb,i,c["lake"],((d>0)&(d<.17+.14*bass))*depth*(.58+.36*go))
    # Kick lifts a broad curl of water with a narrow crest.
    if k<1.55:
        q=u-(.16+2.75*k-.48*k*k+.22*sg*np.sin(t))
        curl=np.clip(1.12-np.abs(q+.17)*2.85,0,1)*min(1.,(1.55-k)*2)
        draw(rgb,i,c["lake"],curl*depth*busy)
        draw(rgb,i,c["salt"],(np.abs(q)<.055)*depth*busy*.76)
    # Each ledge fractures along a different truss rod. On release the
    # fragments rise in ranks, then split into two opposing currents.
    loose=np.where((sg<0)&(n//16%2==1),-1.,1.) if not flood else 1.
    slip=v["flow"]*loose
    if act==3:
        slip=slip*(1.-.35*(~v['lane']))
    spacing=.49 if act!=2 else .66
    coord=(u-slip+.085*sg+.065*v["lane"])/spacing
    row=np.floor(coord+.5).astype(int)%9
    dist=np.abs(coord-np.rint(coord))
    width=(.095+.042*bass+.095*flood)*f.knob["crystals"]
    block=(dist<width)&(d<-.08)
    face=(dist<width*.52)&(v["lane"]^(n//8%2==1))
    strength=depth*(.36+.36*go+.25*flood)
    draw(rgb,i,c["ochre"],block*strength)
    draw(rgb,i,c["salt"],face*block*strength*.64)
    if a<1.15:
        chip=np.abs(u-(3.9-2.8*a+.24*sg*v["side"]))<.26
        draw(rgb,i,c["lake"],chip*depth*busy*(1-a/1.15))
        draw(rgb,i,c["salt"],chip*(v["dust"]>.5)*depth*busy*(1-a/1.15))
    # Refraction across the four short ends of the banks.
    z=v["depth"]
    upper=v["upper"]^invert
    ray=np.sin(8*z+4*v["flow"]+upper*2.1)
    draw(rgb,v["cut"],c["deep"],(ray>.68)*busy*(.55+.35*bass)*(upper==(n//8%2==1)))
    draw(rgb,v["cut"],c["lake"],(np.abs(z-.74+1.9*k)<.22)*busy*(~upper|bool(flood)))
    draw(rgb,v["cut"],c["ochre"],(np.abs(z+.77-1.65*a)<.23)*busy*upper)
    rgb*=s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(.82+.24*flood)
    # Pitch chooses a ledge near the surface. The backbeat alternates
    # banks, and a held vowel keeps its facet bright.
    v["since"]+=b
    v["light"]*=np.exp(-b/1.12)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["since"]>.34):
        j=int(np.rint((1.55+1.84*h.pitch-v["flow"])/spacing))%9
        v.update(note=j, pitch=h.pitch, since=0.)
        v["light"][j]=1.
    v["light"][v["note"]]=max(v["light"][v["note"]],.8*h.level)
    glint=v['light'][row]*(dist<.265)*front
    glint*=np.where(sg==v['side'],1.,.38+.48*flood)
    draw(rgb,i,c["salt"],glint*s.hero_light)
    rgb*=min(1.,.22+3.4*f.energy)
