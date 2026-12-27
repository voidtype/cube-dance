"""Waters of Nazareth. Each brass attack rolls a slab of midnight blue across
a lone lamp, with a broken gold curl and a long black trough. At the first chord
of We Are Your Friends the lake goes flat. One by one answering lanterns light
along the shore. Later their reflections sing back, then the sky joins in."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Waters of Nazareth / We Are Your Friends (Orchestral Version)",
        "artist": "Orchestre Lamoureux/Justice/Thomas Roussel", "bpm": 123.96, "seconds": 239}
SWATCHES = {"ink": "#1518ac", "deep": "#0936fc", "curl": "#bd710d",
            "lamp": "#ffa11e", "wick": "#fff5d1"}
KNOBS = {"swell": Knob(1.,.4,1.65), "lanterns": Knob(1.,.4,1.6)}
PADS = {"breaker": Pad("fire","deep"), "flotilla": Pad("hold","lamp")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    i = np.flatnonzero(cube.posts)
    j = np.flatnonzero(cube.rails)
    m = np.flatnonzero(cube.corners)
    along = np.where(np.abs(z[j])>np.abs(x[j]),x[j],z[j])
    row = np.where(np.abs(z[j])>np.abs(x[j]),(z[j]<0)*2,1+2*(x[j]<0))
    # Three moorings on each bank. Numbered front to back in the order
    # they'll answer the lone boat, not in order along the shore.
    slots = np.clip(np.floor((along+.8)*1.875),0,2).astype(int)
    berths = np.array([[2,0,1],[7,3,5],[10,8,11],[9,4,6]])
    return dict(score=Score(),hero=Hero("stab",310,1150),song=Hero("voice",414,990),
                posts=i,x=np.array([-1.,1.,-1.,1.],np.float32),y=y[i],z=np.array([-1.,-1.,1.,1.],np.float32),
                which=2*(z[i]>0)+(x[i]>0).astype(int),near=z[i]>0,left=x[i]<0, grain=cube.rng.random(i.size).astype(np.float32),
                rails=j, u=along, row=row.astype(np.float32), berth=berths[row,slots], local=along-(slots.astype(np.float32)-1)*.54,
                top=y[j]>0, outer=np.abs(y[j])>.93, corners=m, diag=cube.diagonals[m],
                high=y[m]>0, ahead=z[m]>0, manual=9., tick=0., sea=0., strike=9., snap=9.,
                kick=9., roll=0., pitch=.45, lamps=np.zeros(12,np.float32), wick=0, side=1,
                friends=0., drop=0, count=0, last=9., bass=0., rise=.0, start=0)


def edge(x,w):
    return np.clip((w-np.abs(x))*34+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(strike=9.,kick=9.,snap=9.,roll=0.,drop=0,friends=0.,last=9.,
                 count=0,start=0,manual=9.,rise=0.,bass=0.,hero=Hero("stab",310,1150),song=Hero("voice",414,990))
        v["lamps"].fill(0.)
    brass,voice = v["hero"],v["song"]
    s = v["score"].follow(f,brass)
    e,b = s.ear,f.dt/s.span
    voice.hear(f.audio,e,f.dt,s.span)
    v["tick"] += b
    t = v["tick"]
    if s.drop:
        v.update(start=e.beats,drop=v["drop"]+1,count=0,wick=0,friends=1.)
        if f.track and f.track.phrase:
            v["drop"] = max(v["drop"],sum(p.kind=="chorus" and
                (j==0 or f.track.phrases[j-1].kind!="chorus") for j,p in enumerate(f.track.phrases)
                if p.time<=(f.track.elapsed or 0)+.2*s.span))
        v["lamps"].fill(0.)
        v["lamps"][0] = 1.
    n,D = e.beats-v["start"],v["drop"]
    chord = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,chord)
    call = max(chord,s.storm if D else 0.,float(f.pad["flotilla"].held))
    v["friends"] += (call-v["friends"])*(1-np.exp(-b/.9))
    fleet = v["friends"]
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    k,a = v["kick"],v["snap"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.18))
    bass = v["bass"]
    v["strike"] += b
    v["last"] += b
    v["manual"] = 0. if f.pad["breaker"].pressed else v["manual"]+b
    if brass.note or f.pad["breaker"].pressed:
        v.update(strike=0.,side=-v["side"])
        v["roll"] = 1.
    v["roll"] *= np.exp(-b/1.66)
    if voice.note or (voice.on and abs(voice.pitch-v["pitch"])>.19 and v["last"]>.38):
        v.update(last=0.,pitch=voice.pitch,count=v["count"]+1)
        # Always come home to the three boats in the foreground.
        v["wick"] = (v["count"]%3 if v["count"]%2 else (v["count"]*5+1)%12)
        v["lamps"][v["wick"]] = 1.
    v["lamps"] *= np.exp(-b/1.25)
    shine = max(voice.level,np.exp(-v["last"]/.57))
    v["sea"] += b*(.39+.55*go+.42*brass.level)
    w = v["sea"]
    # A breaker rears up on one side, then pitches over to the other.
    # The sustained strings tilt the water even in the gaps between attacks.
    i,x,y,z = v["posts"],v["x"],v["y"],v["z"]
    near = v["near"]
    take = v["strike"]
    curl = v["roll"]*np.sin(3.1*take+.94*x*v["side"]+.76*z)
    heave = (.15+.24*bass+.12*brass.held)*np.sin(w-1.26*x+.8*z)
    height = -.48+.28*bass+.13*brass.level
    if n//16%2:
        heave *= np.sign(z*x)
    crest = np.clip(height+(.59*curl+heave)*f.knob["swell"],-.73,.74)
    flat = chord*min(1.,max(0.,v["manual"]-1.))
    crest = crest*(1-flat)-.72*flat
    gap = crest[v["which"]]-y
    width = .27+.19*bass+.10*go
    blue = np.clip((width-gap)*18,0,1)*np.clip(gap*24,0,1)
    blue *= (.64+.32*go)*(.19+.81*near)
    gold = edge(gap,.037+.027*v["roll"])*(.52+.4*brass.level)
    # The backbeat shears spray from the curl. Kick throws a second
    # pressure wave up from below, leaving a dark interval between them.
    spray = near*edge(gap+.09+.81*a,.102)*(v["grain"]>.36)*max(0.,1-a)
    push = edge(y+.82-1.62*k,.103)*max(0.,1-k)*go
    blue += push*near
    # One boat rides the swell, on the far lip of the brass wave.
    starboard = (~v["left"])==bool((n//8+D)%2)
    boat = near & (starboard|bool(fleet>.57))
    hull = y-np.clip(crest+.19+.16*v["pitch"]+.08*np.sin(2*t+x),-.62,.68)[v["which"]]
    lamp = edge(hull,.137*f.knob["lanterns"])*boat
    wick = edge(hull,.049)*boat*shine
    trail = (hull<-.12)&(hull>-.56)&boat&(np.sin(y*39+w*2)>.3)
    # In the final chorus the lights are also reflected overhead.
    if D>=3:
        lamp += edge(y+crest[v["which"]]-.03,.065)*near*fleet
    dim = s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    amber = (lamp*(.7+.3*shine)+trail*.46)*s.hero_light
    white = spray*.77*dim+wick*s.hero_light
    for q in range(3):
        rgb[i,q] = ((blue*c["deep"][q]+gold*c["curl"][q])*dim+
                    amber*c["lamp"][q]+white*c["wick"][q])

    # The long low swell curls across the near rail. On the downbeat
    # the whole horizon straightens to a single unbroken gold thread.
    j,u,top,row = v["rails"],v["u"],v["top"],v["row"]
    low = ~top
    ahead = row==0
    drift = np.sin(4*u+w+row*1.57)
    sea = (drift>.58-.18*bass)*low*(1-flat)
    seam = edge(drift-.43,.076)*low*(1-flat)*ahead
    moon = edge(u-.64*np.sin(w*.63+row),.054+.075*brass.level)*top
    thump = edge(np.abs(u)-k*1.29,.102)*low*go*max(0.,1-k)
    snap = edge(u*v["side"]+.84-2.16*a,.13)*top*go*max(0.,1-a)
    ink = ((.56+.28*bass)*sea+thump+.64*moon)*(ahead|v["outer"])
    thread = low & v["outer"]
    gold = seam*.61+thread*fleet*(.44+.56*chord)
    # Singing lights ignite in sequence. The second choir answers above,
    # in the third the upper and lower voices exchange places every bar.
    berth = v["berth"]
    ready = berth<min(12,1+int(s.since*1.68)) if D else berth<1
    if f.pad["flotilla"].held:
        ready = berth<12
    sky = (D>=2 and n//4%2==1) or D>=3
    reply = (low | bool(sky)) & ready
    delta = v["local"]+.044*np.sin(w+berth.astype(np.float32))
    fire = v["lamps"][berth]
    lantern = edge(delta,(.066+.034*fire)*f.knob["lanterns"])*reply
    glow = lantern*fleet*(.61+.48*fire+.33*chord)
    if D>=2:
        glow *= np.where(top==(n//4%2==1),1.,.63)
    # The lead has an immediate, visible answer above the three front berths.
    answer = top & ahead & (berth==v["count"]%3)
    beam = edge(delta,.108)*answer*shine
    weight = (.52+.48*ahead).astype(np.float32)*dim
    gold = gold*weight+glow*dim
    light = (beam+lantern*fire*fleet)*s.hero_light
    for q in range(3):
        rgb[j,q] = ((ink*c["ink"][q]+snap*c["curl"][q])*weight+
                    gold*c["lamp"][q]+light*c["wick"][q])
    p = v["corners"]
    wake = (~v["high"])&v["diag"]&v["ahead"]
    harbour = (~v["diag"])&v["ahead"]&((~v["high"])|bool(sky))
    rgb[p] = (wake*(.43+.51*bass))[:,None]*c["deep"]*dim
    rgb[p] += (harbour*fleet*(.42+.48*chord))[:,None]*c["lamp"]*dim
    rgb *= min(1.,.19+3.7*f.energy)
