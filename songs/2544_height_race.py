"""Two Art Deco towers race for the skyline. Each organ attack lays a storey
and gives the losing tower a ridiculous new hat. Brick flies its pennant first.
Steel cheats by firing a telescopic needle up through its crown and out over
the street. Chrome ribs unfurl from the joint. On the rematch both have needles."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Champ", "artist": "Wolfgang Gartner", "bpm": 129.0, "seconds": 258}
SWATCHES = {"brick":"#ff3014", "steel":"#8398c7", "chrome":"#e2f6ff", "brass":"#ff9e16"}
KNOBS = {"storeys":Knob(1.,.55,1.36), "ribs":Knob(1.,.5,1.45)}
PADS = {"spire":Pad("fire","chrome"), "pennant":Pad("hold","brick")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).T
    post = np.flatnonzero(cube.posts)
    foot = np.flatnonzero((y<0)&~cube.posts)
    roof = np.flatnonzero((y>0)&~cube.posts)
    # Setbacks leave progressively fewer outside strips on successive tiers.
    out = (abs(x[post])>.94).astype(int)+(abs(z[post])>.94)
    side = (x[post]>0).astype(int)
    height = np.clip(.5+y[post]*.58,0,1)
    street = np.where(abs(x[foot])<=abs(z[foot]),x[foot],np.sign(x[foot])*(2-z[foot]))
    floor = 12*height
    tier = (floor//3).astype(int)
    line = (floor%1<.56) | (floor%3<.78)
    facade = (line | (out==2)) & ((tier<=out+1) | (out==2))
    panes = [(floor%1<.42) & ((tier+side+k)%3==0) for k in range(3)]
    return dict(facade=facade, panes=panes, trim=floor%1>.56,
                bars=street*4%1<.53, grating=(abs(street)<.77)&(abs(street*5)%1<.36),
                hero=Hero("lead",420,1120),score=Score(),post=post,side=side,
                front=z[post]>0,out=out, floor=floor, foot=foot, street=street,
                near=z[foot]>-.35, roof=roof, x=x[roof], z=z[roof],
                ribs=[(1-sign*x[roof])+(1-z[roof]) for sign in (-1,1)],
                diag=cube.diagonals, skyline=(y[roof]>.94), round=0, heights=np.array([2.,1.]), hats=np.zeros(2),
                last=1, notes=0, pitch=.45, clock=0., hit=9., nail=9., kick=9.,
                thrust=99., bass=0., start=0, caught=False)


def put(rgb, idx, col, amount):
    j = np.flatnonzero(amount>.01)
    rgb[idx[j]] += col*amount[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(heights=np.array([2.,1.]),hats=np.zeros(2),last=1,notes=0,
                 thrust=99.,hit=9.,nail=9.,kick=9.,bass=0.,start=0,caught=False,round=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop or f.pad["spire"].pressed:
        v.update(thrust=0.,start=e.beats,caught=True)
        v["heights"][:] = (10,8)
    if s.drop:
        v["round"]=s.drops
        if f.track and f.track.phrase:
            phrases=f.track.phrases
            v["round"]=sum(p.kind=="chorus" and (k==0 or phrases[k-1].kind!="chorus")
                           for k,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0))
    if e.kick or s.drop:
        v["kick"]=0.
    if e.snap:
        v["nail"]=0.
    v["hats"] *= np.exp(-dt/1.15)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.155 and v["hit"]>.29):
        # A higher note passes the crane to steel. Repeated chops give
        # brick a run up the other side, until it is two storeys ahead.
        heights = v["heights"]
        k = int(h.pitch>v["pitch"]+.04) if v["notes"]%3 else 1-v["last"]
        if heights[k]-heights[1-k]>=2:
            k=1-k
        if min(heights)>=9 and s.togo>16:
            heights[:] = (3,2) if v["notes"]//16%2 else (2,4)
        heights[k]=min(11,heights[k]+1)
        v["hats"][int(heights[1]<heights[0])]=1
        v.update(last=k,hit=0.,pitch=h.pitch,notes=v["notes"]+1)
    for name in ("clock","hit","nail","kick","thrust"):
        v[name]+=dt
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-dt/.16))
    age, t, low = v["thrust"], v["clock"], v["bass"]
    n=e.beats-v["start"]
    second=v["round"]>=2
    act=(s.scene+int(second))%4
    launch=max(0.,min(1.,(13-age)/3))
    go=max(s.drive,launch)
    lift=min(1.,max(0.,(16-s.togo)/10))
    hit=max(np.exp(-v["hit"]/.41),h.level*.64)
    alive=min(1.,.19+3.5*f.energy)
    strike=max(0.,1-1.38*v["kick"])
    clap=max(0.,1-1.31*v["nail"])
    height=v["heights"]*(1-lift)+lift*np.array([12.,9.])
    height=(height*(1-.72*launch)+np.array([9.,10.])*.72*launch)
    top=np.minimum(height*f.knob["storeys"],12)
    i,side,y=v["post"],v["side"],v["floor"]
    front,out=v["front"],v["out"]
    gap=top[side]-y
    night=np.where(front,1.,.12*go)
    # Each third floor is a heavy lintel. The other floors have inset
    # windows. A new brass cornice stays lit for the length of its note.
    wall=(gap>0) & v["facade"]
    windows=v["panes"][n//2%3]
    for k,paint in enumerate(("brick","steel")):
        body=wall & (side==k)
        put(rgb,i,c[paint],body*night*(.39+.24*go+.18*low+.16*launch))
        put(rgb,i,c["brass"],body*windows*night*(.32+.48*e.air))
    # Hats get more elaborate each time the lead changes hands.
    hat=-gap
    cap=(hat>0)&(hat<.8+(1+v["notes"]%3)*v["hats"][side])&(hat-np.floor(hat)<.48)
    put(rgb,i,c["brass"],cap*front*(.54+.42*v["hats"][side]))
    ledge=(side==v["last"]) & front & (abs(gap-.43)<.78)
    # The kick drives the foundations into the earth. The bass lights
    # ground-floor shop fronts all the way down both sides of the street.
    piston=abs(y-3.45*(1-strike))<1.57
    put(rgb,i,c["brick"],piston*night*strike*go)
    j,d=v["foot"],v["street"]
    avenue=abs(d) if n//16%2 else abs(abs(d)-1)
    shops=(avenue<.22+1.10*low)&v["near"]
    put(rgb,j,c["brass"],shops*v["bars"]*(.36+.46*low))
    put(rgb,j,c["brick"],(abs(abs(d)-strike)<.39)*strike*go*v["near"])
    put(rgb,j,c["steel"],v["grating"]*(.21+.28*go))
    # A hammer on the clap sends rivets down the exposed edges.
    rivet=abs(y-12*clap)<1.52
    put(rgb,i,c["chrome"],rivet*front*go*min(1.,clap*3))
    j,x,z=v["roof"],v["x"],v["z"]
    flag=f.pad["pennant"].held or (top[0]>9.5 and age>12) or lift>.4
    if flag:
        pennant=(x<-.18+.17*np.sin(3*t))&(z>.8)
        put(rgb,j,c["brick"],pennant*(.66+.27*np.sin(8*x-4*t)))
        put(rgb,j,c["brass"],pennant*v["diag"][j]*.8)
    # Chrome breaks out through the roof, bends over the avenue and
    # separates into stepped ribs. After the launch each riff reopens it.
    crown=max(launch,s.storm if v["caught"] else 0.)
    if crown>.07:
        pair=second if launch else bool((n//8+act)%2)
        winner=1 if launch or act==0 else (n//4+act)%2
        for k in ((0,1) if pair else (winner,)):
            reach=min(1.,age*1.7)
            radius=v["ribs"][k]
            length=(1.08 if pair else 1.91)*reach
            if age>2:
                length*=.53+.25*low+.22*hit
            needle=(radius<length)&(z>.77)&(v["skyline"] | (radius<.23))
            fan=radius*(3.1+act*.42)-min(1.,v["hit"]*1.9)*.62-t*.21
            rays=(fan-np.floor(fan)<.48*f.knob["ribs"]) & (radius<(1.12+.67*hit)*reach)
            put(rgb,j,c["brass"],rays*~needle*crown*(.62+.38*hit))
            put(rgb,j,c["chrome"],needle*(.58+.37*hit)*crown)
            tip=abs(length-radius)<.087
            put(rgb,j,c["chrome"],tip*crown)
            shaft=front & (side==k) & ((out==2)|(age<.55)) & (y>5) & (y<8+13*age)
            # Fluted fan below the spire opens in steps from the outside in.
            flutes=front & (side==k) & (out<2) & (y>12-reach*(2.8+2*out+1.4*hit))
            put(rgb,i,c["brass"],flutes*v["trim"]*crown*.95)
            put(rgb,i,c["chrome"],shaft*crown*.9)
    rgb *= s.light*min(1.,max(.13,s.togo/8))
    put(rgb,i,c["chrome"],ledge*(.28+.85*hit)*s.hero_light)
    rgb *= alive
