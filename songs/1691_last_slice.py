"""The last slice of plum cake under a bell of blue glass. A reflection pauses at
each syllable, then slips over the crown. The bass plumps up the layers and each
footstep sends a ripple across the counter. One lip lifts, then the other, spilling
vanilla along the sill. At the last chorus the cover floats off and all eight
corners catch the light. Only crumbs and a cold glint survive closing time."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Into Temptation", "artist": "Crowded House", "bpm": 169.28, "seconds": 273}
SWATCHES = {"plum":"#ac1255", "jam":"#ff355c", "cream":"#ffe9b0",
            "honey":"#ff851e", "glass":"#4288e0", "gleam":"#ccfaff"}
KNOBS = {"slice":Knob(1,.5,1.55), "refraction":Knob(1,.25,2)}
PADS = {"lift":Pad("hold","honey"), "pass":Pad("fire","gleam")}


def setup(cube):
    at = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # Along the glass measured from the knob, down the two sides to the plate.
    arc = np.where(np.abs(x)>y, 2-y, np.abs(x)).astype(np.float32)
    front = z>.73
    return dict(score=Score(fade=False), hero=Hero("voice",275,780),
                arc=arc, x=x, y=y, z=z, front=front, side=np.sign(x),
                lip=(np.abs(x)>.75)&(np.abs(z)>.74), floor=y<-.76,
                cold=front & (y>-.82),
                radius=np.hypot(x-.76,z-.91), arm=at.arm, grain=at.grain,
                slice=at.gaps[:,5]*2, lace=cube.diagonals,
                stripe=(at.lane.astype(np.float32)-.5), tick=0., phase=0.,
                step=9., tap=9., gleam=9., lean=0., aim=0., bass=0., lift=0., chorus=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(step=9.,tap=9.,gleam=9.,lean=0.,aim=0.,lift=0.,bass=0.,chorus=0.,
                 hero=Hero("voice",275,780))
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    x,y,z=v["x"],v["y"],v["z"]
    def lay(tone,mask,power):
        i=np.flatnonzero(mask)
        if i.size:
            a=power if np.isscalar(power) else power[i]
            for channel,tint in enumerate(c[tone]):
                rgb[i,channel]+=tint*a

    v["tick"]+=b
    v["step"]=0. if e.kick else v["step"]+b
    v["tap"]=0. if e.snap else v["tap"]+b
    v["gleam"]+=b
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.28))
    if s.drop:
        v["chorus"]=s.drops
        if f.track and f.track.phrases:
            v["chorus"]=sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15)
    act=v["chorus"]
    final=act>=3
    opening=max(0.,min(1.,(17-s.since)/6))
    goal=max(float(f.pad["lift"].held),opening, float(final)*(.62+.38*s.drive))
    v["lift"]+=(goal-v["lift"])*(1-np.exp(-b/(.6 if goal>v["lift"] else 4)))
    lift=v["lift"]
    build=min(1.,max(0.,1-s.togo/10))
    live=.13+.87*min(1.,2.55*f.energy)
    go=max(s.drive,.65*min(1.,f.energy*2.3),opening)
    if h.note or f.pad["pass"].pressed:
        v["gleam"]=0.
        v["aim"]+=1.55 if f.pad["pass"].pressed else .24+.34*h.pitch
    v["lean"]+=(v["aim"]-v["lean"])*(1-np.exp(-b/.38))
    v["phase"]+=b*(.053+.068*go)*(1-.54*(s.scene%2))
    phase=v["phase"]+v["lean"]
    note=max(h.level,np.exp(-v["gleam"]/.7))
    # The near lip rises first, hinging on the opposite side.
    opposite=(act==2)
    tilt=(1 if opposite else -1)*x
    rise=lift*(1.92 if final else .59+.47*tilt)
    d=v["arc"]+rise
    glass=v["cold"] & (y>rise-1.04)
    face=np.where(v["front"],1.,.38).astype(np.float32)
    outer=np.abs(x)+np.abs(z)>1.84
    rim=v["lip"] & (np.abs(y+.77-rise)<.067+.065*go)
    lay("glass",rim,face*.65)
    lay("glass",glass & (outer | (y>.87)) & (v["stripe"]>.19) & (d<1.28+.66*np.cos(phase)),
        face*(.37+.14*go)*(1-.85*lift))
    # Fingers on the knob. A sharp sound rings both ways down the curved glass.
    cap=(y>.78)&v["front"]
    lay("glass",cap & (np.abs(x)<.19+.21*build),.63)
    lay("cream",cap & (np.abs(np.abs(x)-.14)<.064) & (build>.16),.95)
    ring=d-1.84*v["tap"]
    lay("gleam",glass & (np.abs(ring)<.21+.14*go),face*max(0.,1-v["tap"]*.46)*(.38+.45*go))
    if s.since<.8:
        lay("honey",v["lip"] & (y<-.1) & (tilt>0),.84*(1-s.since/.8))
    # The wedge rises in three distinct layers from the near right corner.
    bass=v["bass"]
    size=(.52+.32*bass+.10*go)*f.knob["slice"]
    r=v["slice"]/size
    lean=(y+1+.12*(x-1)+.09*(z-1))/size
    lay("plum",r<1.,.78+.25*bass)
    lay("jam",(r<1.) & ((lean<.1)|(np.abs(lean-.32)<.08)),.58+.32*bass)
    lay("cream",(r<1.) & (np.abs(lean-.56)<.082),.92)
    lay("cream",(r<1.) & (np.abs(lean-.23)<.028),.53)
    # A polished counter reflects the slice. A footfall ripples out from under it.
    floor=v["floor"]
    dist=v["radius"]
    lay("plum",floor & (dist<1.02+.44*bass) & (v["stripe"]<.06),.51+.21*go)
    wake=dist-1.73*v["step"]
    lay("jam",floor & (z>-.15) & (np.abs(wake)<.18+.14*go),max(0.,1-v["step"]*.42)*(.48+.48*go))
    lay("cream",floor & (z>-.15) & (np.abs(wake+.22)<.059),max(0.,.82-v["step"]*.31))
    if lift>.01 or opening:
        # At the second lift the stream divides and runs in from both ends.
        run=(1-tilt)+.63*(1-z) if not opposite else 1-np.abs(x)+.6*(1-z)
        edge=np.abs(run-(s.since%4)*1.02)
        spill=floor & (run<.31+3.5*lift) & ((z>.72)|(edge<.52))
        rgb[spill]*=.18
        lay("honey",spill,.45+.44*lift)
        lay("cream",spill & (edge<.27),.84)
        heat=v["arm"]-.12*np.sin(2.8*v["tick"]-x*2-y)
        caught=(y<0)|(final & (lift>.45))
        lay("honey",caught & (heat<.14+.24*lift+.085*bass),(.45+.41*opening)*lift)
        lay("cream",caught & v["lace"],lift*(.54+.41*note))
    rgb*=live*(1-.68*build)*(1-.16*note)
    # Each syllable nudges a bright double crescent along the front arch.
    centre=(2.26-.75*build)*np.sin(phase)
    q=v["side"]*d-centre+v["stripe"]*.18+(z-1)*.23
    width=(.18+.17*note)*f.knob["refraction"]
    reflect=v["cold"] & (y>-.72)
    lay("glass",reflect & (np.abs(q)<width+.26),face*(.46+.21*note)*live)
    lay("gleam",reflect & ((np.abs(q)<width*.67)|(np.abs(q-width-.19)<.072)),
        face*(.46+.55*note)*(1-.45*build)*live)
    if final:
        lay("cream",v["front"] & (np.abs(v["arm"]-.32-.34*h.pitch)<.115),note*live)
