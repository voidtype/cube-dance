"""Seventeen. A bent mint ID under ultraviolet light. A lilac mugshot,
three digits that won't stay put and a torch that jumps on every syllable.
The security foil comes to life at the drop. A pink bird unfolds across
the posts, beats its wings over the doorway, and the rope falls away.
Seventeen lamps mark the escape, one stubbornly out of step with the bar."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"Seventeen (Skrillex AKA Sonny Moore Remix)", "artist":"Casxio, Skrillex AKA Sonny Moore", "bpm":128.0, "seconds":298}
SWATCHES = {"mint":"#24ffbc","print":"#b785ff","uv":"#5520ff","foil":"#ff0084","tip":"#ffd2f6"}
KNOBS = {"bend":Knob(1,0,2), "wing":Knob(1,.45,1.45)}
PADS = {"release":Pad("fire","foil"),"forge":Pad("hold","print")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    p=np.flatnonzero(cube.posts&(z>.72))
    echo=np.flatnonzero(cube.posts&(z<-.72))
    roof=np.flatnonzero(cube.rails&(y>0))
    foot=np.flatnonzero(cube.rails&(y<0)&(z>.72))
    corners=np.flatnonzero(cube.corners&(z>0))
    # Unfold the front doorway from lower left to lower right into seventeen
    # facets. The edge of the hologram continues up and over both shoulders.
    u=np.where(cube.posts,np.where(x<0,1+y,5-y),
               np.where(cube.corners,np.where(y>0,3+np.sign(x),3+3*np.sign(x)),3+x))
    face=np.flatnonzero((z>.72)&((y>0)|cube.posts|cube.corners))
    index=np.clip(u[face]*17/6,0,16.999)
    across=np.where(abs(x)<abs(z),x,z)
    return dict(score=Score(),voice=Hero("voice",310,1180),bass=Hero("bass",50,210),
                p=p,echo=echo,roof=roof,foot=foot,corners=corners,face=face,diag=cube.diagonals,
                outer=(abs(x)>.93)|(abs(y)>.94),front=z>.72,side=np.sign(x),y=y,
                axis=across,depth=np.where(z>.72,1.,np.where(z<-.72,.06,.135)).astype("f"),
                cell=index.astype(int),within=index%1,along=u[face],
                now=0.,start=0,esc=99.,age=9.,k=9.,a=9.,hand=1,slip=0.,want=0.,
                photo=0.,serial=0,count=0,pitch=.5,stamp=np.zeros(17,"f"),wing=0.,low=.0)


def stripe(d,w):
    return np.clip((w-abs(d))*42+.5,0,1)


def paint(rgb,i,c,a):
    for j in range(3):
        rgb[i,j]+=c[j]*a


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",310,1180),bass=Hero("bass",50,210),now=0.,start=0,
                 esc=99.,age=9.,k=9.,a=9.,hand=1,slip=0.,want=0.,serial=0,count=0,wing=0.,low=0.)
        v["stamp"][:]=0.
    h=v["voice"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    bass=v["bass"].hear(f.audio,e,f.dt,s.span)
    v["now"]+=b
    if s.drop:
        v.update(count=s.drops,start=e.beats,serial=0)
        if f.track and f.track.phrase:
            v["count"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    if s.drop or f.pad["release"].pressed:
        v.update(esc=0.,wing=0.)
        v["stamp"][:]=0
    else:
        v["esc"]+=b
    n=e.beats-v["start"]
    mirror=1 if n//16%2 else -1
    act=(n//32+v["count"])%4
    duet=v["count"]>=2
    t=v["esc"]
    fly=max(0.,min(1.,( (31 if duet else 17)-t)/3))
    go=max(s.drive,fly)
    v["age"]+=b
    v["k"]=0. if e.kick or s.drop else v["k"]+b
    v["a"]=0. if e.snap else v["a"]+b
    if e.snap:
        v["hand"]*=-1
    v["low"]+=(bass.level-v["low"])*(1-np.exp(-b/.16))
    low=float(v["low"])
    if bass.note or e.kick:
        v["want"]=(.11+.18*low)*(1 if n//8%2 else -1)
    v["want"]*=np.exp(-b/.56)
    v["slip"]+=(v["want"]-v["slip"])*(1-np.exp(-b/.12))
    v["stamp"]*=np.exp(-b/.65)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["age"]>.33):
        v.update(age=0.,pitch=h.pitch)
        # Each recognition leaves its own fingerprint in the foil.
        v["serial"]=(v["serial"]+(5,7,11,3)[act])%17
        v["stamp"][v["serial"]]=1.
    kick=max(0.,1-v["k"]*1.5)
    snap=max(0.,1-v["a"]*1.6)
    sing=max(.59*h.level,float(np.exp(-v["age"]/.45)))
    build=max(0.,1-s.togo/8)
    live=min(1.,.19+3*f.energy)
    light=live*s.light*(1-.87*build)
    card=light*(1-.94*fly)
    bend=f.knob["bend"]*float(v["slip"])
    # The card rotates end for end. Bass bends the laminate, one digit
    # slides free and the other two lock to the small portrait opposite.
    i=v["p"]
    side=v["side"][i]
    y=v["y"][i]
    photo=side==mirror
    height=.29*np.sin(v["now"]*.39)+.23*side*bend
    if act==1:
        height=.43*side*(1-2*kick)
    if act==2:
        height=.38*np.sign(mirror)*np.cos(v["now"]*.67)
    face=y-height
    head=stripe(face-.14,.114+.061*sing)
    shoulder=stripe(face+.22,.095+.064*low)
    portrait=(head+shoulder)*photo
    digit=y+(.22 if act==3 else 0.)-.11*side
    drop=bend+(.33 if f.pad["forge"].held else 0.)
    date=stripe(digit-.37,.081)+stripe(digit,.073)+stripe(digit+.37-drop,.086)
    perforation=(abs(y)>.63+.11*side*bend)&v["outer"][i]
    ink=card*(.67+.12*go)
    paint(rgb,i,c["mint"],perforation*ink*(.50+.34*go))
    paint(rgb,i,c["print"],portrait*ink*(.68+.32*sing))
    paint(rgb,i,c["mint"],date*(~photo)*ink*(.64+.32*low))
    # Rope across the entrance. The kick knocks the clasp sideways,
    # then it parts cleanly and runs off both ends as the bird takes off.
    i=v["foot"]
    x=v["axis"][i]
    clasp=abs(x-.44*mirror*(kick-.33))
    open_gap=fly*min(1.,t*1.3)
    rope=(abs(x)>open_gap)*v["depth"][i]*light
    weave=abs(x*3.25-bend-np.rint(x*3.25-bend))
    paint(rgb,i,c["uv"],rope*(weave<.27)*(.41+.32*go))
    paint(rgb,i,c["mint"],stripe(clasp,.15+.16*kick)*rope)
    # Holographic laminate. Snare flips which corner is in the light.
    i=v["corners"]
    active=(v["side"][i]*np.sign(v["y"][i])==v["hand"])
    paint(rgb,i,c["mint"],active*(~v["diag"][i])*card*v["depth"][i]*(.37+.44*snap))
    paint(rgb,i,c["uv"],(~active)*v["diag"][i]*card*v["depth"][i]*(.24+.41*go))
    i=v["roof"]
    x=v["axis"][i]
    scan=(x*v["hand"]+.78-min(1.,v["a"]*1.72)*1.56)
    press=stripe(scan,.23+.09*low)*max(0.,1-v["a"])
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["k"]%1
    hat=max(0.,1-abs(phase-.5)*5)*min(1.,3*e.air)
    grain=x*4+.5*(n%2)
    film=stripe(grain-np.rint(grain),.21)
    paint(rgb,i,c["print"],press*card*v["depth"][i])
    paint(rgb,i,c["mint"],film*card*v["depth"][i]*(.18+.72*hat))
    # UV follows the voice over the card in long glides, but a syllable
    # makes a sharp local print even when the torch is elsewhere.
    i=v["face"]
    cell,w=v["cell"],v["within"]
    d=v["along"]
    spot=3+2.72*np.sin(v["now"]*(.33+.15*go)+.4*mirror)
    torch=stripe(d-spot,.25+.24*sing)
    paint(rgb,i,c["uv"],torch*card*(.43+.37*sing))
    paint(rgb,i,c["tip"],v["stamp"][cell]*(abs(w-.5)<.425)*s.hero_light*live)
    # A bird with articulated wings. On the second escape each wing
    # gains a delayed twin. The tips fold up on the snare and open on bass.
    if fly:
        v["wing"]+=b*(2.35+.75*low)
        span=f.knob["wing"]*(.94+.25*low+.26*kick)
        radius=abs(d-3)
        root=2.45-1.68*min(1.,t/3.5)+.53*np.sin(v["wing"]*.5)
        reach=span*(.87+.39*np.cos(v["wing"])+.27*snap)
        across=radius-root
        bone=abs(across)-reach
        feathers=across*3.25+.38*np.sign(d-3)*np.sin(v["wing"])
        plume=stripe(feathers-np.rint(feathers),.376)*(bone<0)
        if duet:
            plume=np.maximum(plume,stripe(bone-.43,.14))
        shine=fly*light
        paint(rgb,i,c["foil"],plume*shine*1.25)
        paint(rgb,i,c["tip"],stripe(bone,.092)*shine*(.68+.34*sing))
        paint(rgb,i,c["print"],stripe(radius-root,.15)*shine)
        # Seventeen steps, the last one hangs into the next bar.
        lamp=np.clip(t*2.05-cell+.55,0,1)*(abs(w-.5)<.355)
        paint(rgb,i,c["mint"],lamp*(1-.91*plume)*shine*(.35+.61*(cell==16)))
        # A pink reflection opens behind the bird with the opposite beat.
        i=v["echo"]
        shadow=stripe(v["y"][i]-.59*np.sin(v["wing"]-.44),.38+.16*low)
        paint(rgb,i,c["foil"],shadow*shine*.71)
        i=v["corners"]
        paint(rgb,i,c["foil"],v["diag"][i]*(v["y"][i]>0)*shine)
        i=v["roof"]
        trail=abs(v["axis"][i])-.51-.3*np.sin(v["wing"])
        paint(rgb,i,c["foil"],stripe(trail,.29)*shine*(~v["front"][i])*(.74+.36*low))
