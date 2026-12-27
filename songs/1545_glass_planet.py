"""A glass matte for Another Planet. The strings lay a jade and ochre limb on
the glass, leaving a clear slit with three tiny people walking in it. At the
drop the pane shoots sideways, exposing a turning crimson giant. Sub notes
jerk its belts round, the kick pushes out a bow shock, the snare tears open
a rift. Each violin attack sets a white storm spinning on the new horizon.
The second matte splits in two and the planet rolls over its pole."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Another Planet - Original Mix", "artist":"Pendulum", "bpm":173.0, "seconds":467}
SWATCHES = {"jade":"#00bb83","ochre":"#ed8410","storm":"#ffebe5",
            "giant":"#ed001a","rift":"#ff2247"}


def setup(cube):
    x,y,z = np.ascontiguousarray((cube.xyz/1.3).T,dtype=np.float32)
    # Unit normals for a sky as large as the frame. Texture is carried by
    # these normals when the planet turns under a stationary light.
    norm = np.sqrt(x*x+y*y+z*z)
    angle = np.arctan2(y,x)
    i = np.flatnonzero(z>.74)
    return dict(hero=Hero("lead",286,995),bass=Hero("bass",49,209),score=Score(),
                x=x,y=y,z=z,face=i,angle=angle,theta=angle[i],
                nx=x/norm,ny=y/norm,nz=z/norm,near=z>.74,
                depth=np.where(z>.72,1.,np.where(z>-.26,.62,.13)).astype(np.float32),
                flank=z>-.26,
                time=0.,turn=0.,horizon=0.,push=0.,pitch=.5,hit=9.,kick=9.,tear=9.,
                layer=0.,side=1,dab=0,start=0,rounds=0,glide=0.)


def daub(rgb,i,tone,amount):
    use = np.flatnonzero(amount>.01)
    rgb[i[use]] += tone*amount[use,None]


def arc(angle,centre):
    # A signed shortest distance on the skydome, in radians.
    w = angle-centre
    return w-6.2831853*np.rint(w/6.2831853)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",286,995),bass=Hero("bass",49,209),
                 time=0.,turn=0.,horizon=0.,push=0.,pitch=.5,hit=9.,kick=9.,tear=9.,
                 layer=0.,side=1,dab=0,start=0,rounds=0,glide=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    sub = v["bass"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,rounds=s.drops,layer=1.,turn=0.,push=0.)
        if f.track and f.track.phrase:
            parts = f.track.phrases
            v["rounds"] = max(s.drops,sum(p.kind=="chorus" and (not j or parts[j-1].kind!="chorus")
                                          for j,p in enumerate(parts) if p.time<=(f.track.elapsed or 0)))
    v["time"] += b
    v["hit"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.15 and v["hit"]>.24):
        v.update(dab=v["dab"]+1,pitch=h.pitch,hit=0.)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["tear"] = 0. if e.snap else v["tear"]+b
    if e.snap:
        v["side"] *= -1
    n = e.beats-v["start"]
    reverse = 1-2*(n//8%2)
    pair = n//16%2
    act = s.scene%4
    double = v["rounds"]>=2
    release = min(1.,max(0.,(13-s.since)/4))
    intro = f.track and f.track.phrase and f.track.phrase.kind in ("intro","outro")
    go = max(release,s.drive*(.41 if intro else 1.))
    low = min(1.,.62*sub.level+.56*e.rumble)
    if sub.note:
        v["push"] += (.19+.21*sub.pitch)*go
    impulse = v["push"]*(1-np.exp(-b/.13))
    v["push"] -= impulse
    v["turn"] += (b*(.06+.17*go+.18*low)+impulse)*(-1 if double else 1)
    v["horizon"] += b*(.066+.064*go)
    v["glide"] += (h.level-v["glide"])*(1-np.exp(-b/.38))
    voice = max(np.exp(-v["hit"]/.44),h.level)
    # The pane rides back into place over the breakdown.
    giant = float(s.drops>0 and (s.storm>.57 or s.since<24))
    v["layer"] += (giant-v["layer"])*(1-np.exp(-b/2.8))
    t,turn = v["time"],v["turn"]
    x,y,z,angle = v["x"],v["y"],v["z"],v["angle"]
    near,depth = v["near"],v["depth"]
    tilt = -.97+.47*np.sin(v["horizon"])+.27*np.cos(.23*t)
    i,theta = v["face"],v["theta"]
    k,tear = v["kick"],v["tear"]
    # Hard travelling glass edge. During the first beat a fraction of the giant
    # is already visible. The second time two shutters part from the centre.
    layer = v["layer"]
    slide = min(1.,s.since/1.62)**.72
    if slide<1:
        cut = abs(x) if double else .5+.5*x
        screen = cut-(.26+.81*slide)
        glass = screen>0
        seen = ~glass
    else:
        glass = 1-layer
        seen = layer
    window = -1.59+.36*np.sin(.28*t)
    if layer<.98 or slide<1:
        # An eccentric circular edge, the visible brush hairs a comb of
        # smaller arcs. The kick jars the wet paint across the glass.
        shift = (np.sign(x) if double else 1)*slide*1.23 if slide<1 else 0.
        a = x-shift-.64*np.cos(tilt)
        d = np.sqrt(a*a+(y-.64*np.sin(tilt))**2)-1.23-.13*e.thump*go
        extent = .18+.17*v["glide"]+.11*low
        hairs = np.sin(38*d+3*angle+.5*turn)
        clear = abs(arc(angle,window))<.244
        wet = ((d<extent)&(d>-.36)&((hairs>-.46)|(abs(d)<.125))) & ~clear
        pane = (near|((z>-.28)&(x*reverse<0)))*glass
        jade = wet*pane*(.48+.24*low+.16*v["glide"])
        rim = ((abs(d)<.084+.073*voice)|((d<-.17)&(d>-.26)&(hairs>0))) & ~clear
        gold = rim*pane*(.53+.25*voice)
        # A snare lifts the brush off the paint in one long dry stroke.
        if tear<1.12:
            scratch = abs(arc(angle,tilt+v["side"]*(1.73-2.64*tear)))
            gold += (scratch<.43)*pane*(~clear)*go*.79
        if k<1.:
            shock = abs(d+.69-1.74*k)
            jade += (shock<.16)*go*v["flank"]*glass*(1-.52*k)
        for j in range(3):
            rgb[:,j] += jade*(1-.76*rim)*c["jade"][j]+gold*c["ochre"][j]
        tiny = arc(theta,window)
        feet = abs(tiny-.042*np.sin(2*t)-.104*np.rint((tiny-.042*np.sin(2*t))/.104))
        people = (feet<.022)&(abs(tiny)<.184)
        daub(rgb,i,c["storm"],people*.94*(glass[i] if slide<1 else glass))
    if layer>.02:
        # The light turns through four views of the globe. Its day side has
        # broken cloud belts. Leave a dark channel behind the limb.
        spin = turn*(.67 if act==2 else .36)
        axis = (1.4 if double else .36)+.49*np.sin(spin)+act*.71
        nx,ny,nz = v["nx"],v["ny"],v["nz"]
        meridian = nx*np.cos(axis)+ny*np.sin(axis)
        across = ny*np.cos(axis)-nx*np.sin(axis)
        lat = across*np.cos(spin)+nz*np.sin(spin)
        day = meridian+.29*nz+.21*np.sin(turn)
        clouds = 8.2*lat+1.51*np.sin(4*meridian+turn)+2*turn
        lines = np.sin(clouds)
        belt = (lines>.49-.29*low)&(day>-.03)
        edge = abs(day)<.081+.068*low
        back = (day<-.35)&(lines>.88)&near
        red = (belt*.81+back*.47)*depth
        rose = edge*depth*(.64+.26*low)
        if k<1.15:
            shock = abs(day+.53-1.48*k)
            red += (shock<.139+.063*low)*go*depth*(day>-.48)
        if tear<1.1:
            split = abs(lat-v["side"]*(.68-1.26*tear))
            rose += (split<.135)*go*depth*max(0.,1-.8*tear)
        if release:
            red += (abs(day-.48)<.208)*release*.78*depth
            rose += ((lines<-.67)&near&(day>-.28))*release*.61
        red *= v["flank"]
        rose *= v["flank"]
        for j in range(3):
            rgb[:,j] += (red*c["giant"][j]+rose*c["rift"][j])*seen
        if slide<1:
            rgb += ((abs(screen)<.066)*near*.91)[:,None]*c["storm"]
    rgb *= s.light*(.14+.86*min(1.,max(0.,s.togo/10)))*(1-.21*h.shine)
    # Each attack puts a new curling brush tip on the rim. Once the glass
    # has gone it becomes the eye of a great storm with a dark moat.
    focus = tilt+(.83+1.14*v["pitch"])*(1-2*(v["dab"]%2))
    if layer>.5:
        focus += .33*turn
    gap = abs(arc(theta,focus))
    twin = (gap>1.57)&(pair==1)&(go>.49)
    gap = np.where(twin,abs(np.pi-gap),gap)
    r = .113+.10*voice+.052*layer
    rgb[i[gap<r+.129]] *= .12
    daub(rgb,i,c["storm"],(gap<r)*(.38+.54*voice)*(1-.48*twin)*s.hero_light)
    daub(rgb,i,c["rift"] if layer>.5 else c["jade"],
         (abs(gap-r-.101)<.042)*(.57+.38*voice)*s.hero_light)
    rgb *= min(1.,.21+3.6*f.energy)
