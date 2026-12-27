"""Muyè. Red gourds in loose indigo nets play across the front corners.
A cowrie with a black slit rolls from one net to another on the lead.
The first drop shakes the nets clean off. The second turns the gourds
inside out, shells outside, a red pulse in the middle of each.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API=1
SONG={"title":"Muyè","artist":"Keinemusik (Rampa, Adam Port, &ME)","bpm":120.0,"seconds":469}
SWATCHES={"clay":"#c81a04","red":"#ff3907","shell":"#ffe2ae","indigo":"#3423ff","seed":"#ff9251"}
KNOBS={"swing":Knob(1,.2,1.65),"mesh":Knob(1,.62,1.48)}
PADS={"shake":Pad("fire","shell"),"invert":Pad("toggle","indigo")}


def setup(cube):
    xyz=(cube.xyz/1.3).astype(np.float32)
    x,y,z=xyz.T
    # Four near gourds. Three branches of net per gourd. Their knots
    # share a centre but the shells can slide on each cord independently.
    front=np.flatnonzero(z>0)
    p=xyz[front]
    offset=.94-abs(p)
    arm=np.argmax(offset,axis=1)
    gap=np.linalg.norm(offset,axis=1).astype(np.float32)
    # Clockwise from the lower left.
    which=np.where(p[:,1]<0,np.where(p[:,0]<0,0,1),np.where(p[:,0]>0,2,3))
    back=np.flatnonzero((z<=0)&(abs(x)>.8))
    far=xyz[back]
    path=np.where(abs(far[:,2])<abs(far[:,1]),-far[:,2],1.88-abs(far[:,1]))
    return dict(h=Hero("lead",302,706),score=Score(),front=front,arm=arm,which=which,
                gap=gap,edge=np.max(offset,axis=1),cross=cube.diagonals[front],
                back=back,path=path,high=far[:,1]>0,side=far[:,0]>0,
                seed=(.13*(arm-1)+.11*which).astype(np.float32),
                t=0.,kick=9.,snare=9.,off=9.,lead=9.,pitch=.4,hit=0,start=0,
                loose=99.,second=False,drum=0,low=.3,spin=0.,last=0.,
                force=np.zeros(4,np.float32),shiver=np.zeros(4,np.float32))


def paint(rgb,i,c,m):
    j=np.flatnonzero(m>.013)
    rgb[i[j]]+=m[j,None]*c


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(h=Hero("lead",302,706),t=0.,kick=9.,snare=9.,off=9.,lead=9.,start=0,
                 loose=99.,second=False,hit=0,drum=0,spin=0.)
        a["force"][:]=0
        a["shiver"][:]=0
    h=a["h"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for key in ("kick","snare","lead","off","loose","t"):
        a[key]+=b
    if s.drop:
        a.update(loose=0.,start=e.beats,second=s.drops%2==0,drum=0)
        if f.track and f.track.phrase:
            a["second"]=any(p.kind=="chorus" and p.end<(f.track.elapsed or 0)-8*s.span
                            for p in f.track.phrases)
    if f.pad["shake"].pressed:
        a["loose"]=0.
    free=a["loose"]
    burst=min(1.,max(0.,(12-free)/4))
    go=max(burst,s.drive)
    second=a["second"]^f.pad["invert"].active
    n=e.beats-a["start"]
    act=(n//32+2*second)%4
    across=n//8%2
    pair=n//16%2
    t=a["t"]
    a["low"]+=(e.rumble-a["low"])*(1-np.exp(-b/.15))
    bass=a["low"]
    a["force"]*=np.exp(-b/.51)
    a["shiver"]*=np.exp(-b/.44)
    if e.kick or s.drop:
        a["kick"]=0.
        a["drum"]+=1
        side=(a["drum"]+across)%2
        a["force"][side]=1.
        a["force"][side^1]=.62
        if pair or act==2:
            a["force"][side^2]=1.
    if e.snap:
        a["snare"]=0.
        a["shiver"][2+a["drum"]%2]=1.
        a["shiver"][3-a["drum"]%2]=.7
    if h.note or (h.on and a["lead"]>.25 and abs(h.pitch-a["pitch"])>.16):
        # Low and high calls each have two answering instruments.
        high=h.pitch>.44
        pick=(2 if high else 0)+((a["hit"]+1)%2)
        a.update(lead=0.,pitch=h.pitch,hit=pick)
        a["shiver"][pick]=1.
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else a["kick"]%1
    if phase>=.5>a["last"] and e.air>.025:
        a["off"]=0.
    a["last"]=phase
    hat=min(1.,e.air*5)*np.exp(-a["off"]/.24)
    a["spin"]+=b*(.07+.22*go+.13*bass)
    # The four drum bodies rock against one another. In the long
    # breakdown one instrument at a time hangs from the upper pair.
    i,d,j,r=a["front"],a["gap"],a["which"],a["arm"]
    beat=a["kick"]
    clap=a["snare"]
    home=(a["hit"]+2)%4
    strength=np.array([.97,.84,.7,.58],np.float32)
    if act==1:
        strength=np.array([.54,.78,.98,.82],np.float32)
    elif act==2:
        strength=np.array([1.,.61,.98,.59],np.float32)
    elif act==3:
        strength=np.array([.67,.92,.61,1.],np.float32)
    if across:
        strength=strength[::-1].copy()
    strength*=.62+.38*go
    strength[home]*=.65+.35*go
    strength[a["hit"]]=1
    # Trade the lead in pairs. Leave the resting instruments dark
    # except where the kick, the snare or a solo actually touches them.
    partner=(1,3,2,3)[act] if not across else (3,2,1,1)[act]
    anchor=((n//4)%4 if go>.5 else a["hit"])
    active=(j==anchor)|(j==(anchor^partner))
    weight=strength[j]
    power=a["force"][j]
    shake=a["shiver"][j]
    phi=np.arange(4)*1.57
    sway=np.sin(phi+t*(.4+.32*go))+.38*np.sin(t*1.73-phi)
    rock=(sway.astype(np.float32)[j]*.12+power*.23-shake*.19)*f.knob["swing"]
    # The shell is cut as a rounded vessel. Move its rim relative to
    # the net so the beads lag behind the hollow wood on impact.
    rim=(.21+.32*bass+.21*power+.16*burst)*weight
    rim+=np.where(r==0,rock,np.where(r==1,-rock,rock*.4))
    depth=rim-d
    hot=np.clip((depth+.05)*17,0,1)
    groove=abs(depth-.095)<.034
    dark=groove|((depth>.2)&a["cross"])
    paint(rgb,i,c["clay"],hot*(~dark)*(.54+.41*go))
    paint(rgb,i,c["red"],hot*(~dark)*(.18+.61*power+.21*burst))
    paint(rgb,i,c["seed"],(abs(depth)<.038)*(.48+.42*go))
    # Indigo knots with staggered rows of cowries, first on the outside
    # of the wood, then cupped inside it after the second drop.
    along=d-rim+.43*rock+shake*.17*np.cos(10*clap)
    if second:
        along=.76-d-.48*rim-.47*rock
    cell=(along*(3.35+.59*pair)*f.knob["mesh"]+a["seed"]+.22*hat)%1
    extent=.16+.21*go+.13*bass
    net=(along>.045)&(along<extent)
    paint(rgb,i,c["indigo"],net*(cell<.60)*(.49+.47*go))
    paint(rgb,i,c["shell"],net*(cell<.18)*(.24+.57*shake+.36*hat))
    rgb[i[~active]]*=0.
    # Snare opens both top gourds in an arc toward the opposite player.
    if clap<1.:
        ring=abs(d-.16-1.07*clap)
        spray=(ring<.14)&(j>=2)
        paint(rgb,i,c["seed"],spray*(.31+.69*go))
    # The kick rolls down the floor from the two feet to the centre.
    kick=abs(a["edge"]-.06-beat*1.55)
    paint(rgb,i,c["red"],(kick<.22)*(j<2)*(r!=1)*go)
    # Shells that have slipped off the net carry the rhythm into depth.
    o,path,high=a["back"],a["path"],a["high"]
    slip=(path*1.51-a["spin"]+a["side"]*.4)%1
    paint(rgb,o,c["indigo"],(slip<.16+.12*bass)*(~high)*go*.69)
    paint(rgb,o,c["seed"],(slip<.11)*high*(.19*go+.75*hat))
    if clap<1.28:
        paint(rgb,o,c["clay"],(abs(path-1.62*clap)<.22)*high*go)
    if burst:
        # Peel the mesh away in one piece, then individual shells come
        # off the corners in waves. The reprise sucks them back in.
        run=free*(1 if second else -1)
        spills=(d+.64*run+.08*r)%.81
        paint(rgb,i,c["indigo"],(spills<.27)*burst*.97)
        paint(rgb,i,c["shell"],(spills<.115)*burst*.95)
        train=(path+run*.87)%1.18
        paint(rgb,o,c["red"],(train<.34)*burst*.88)
        paint(rgb,o,c["shell"],(train<.12)*burst)
    rgb*=s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    # One large seed with a black mouth. The lead chooses the gourd,
    # and the pitch chooses how far up the neck it is caught.
    note=max(h.level,np.exp(-a["lead"]/.49))
    centre=.33+.43*a["pitch"]+.096*np.sin(t*1.8)
    mouth=abs(d-centre)
    on=(j==a["hit"])&(r!=2)
    mask=on&(mouth<.22+.12*note)
    rgb[i[mask]]*=.075
    paint(rgb,i,c["shell"],mask*(mouth>.041)*(.57+.57*note)*s.hero_light)
    rgb*=min(1.,.15+3.3*f.energy)
