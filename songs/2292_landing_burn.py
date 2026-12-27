"""Two returning boosters, porcelain tanks with a black interstage and little copper grid fins.
Each phrase of the processed voice sends an amber radio call from one nose to the other.
They fall together into a last-instant blue landing burn. The legs lock and vapour rolls
back up the gantries. Next time one lands late, then on the last return both bounce
back off their pads in short powered hops, in time with the bass."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Don’t Doubt ur Vibe", "artist": "Elon “EDM” Musk", "bpm": 124.0, "seconds": 241}
SWATCHES = {"tank": "#bbdcff", "fuel": "#0844ff", "jet": "#00caff",
            "core": "#e4fcff", "radio": "#ff7909"}
KNOBS = {"hover": Knob(0., -.12, .24), "thrust": Knob(1., .45, 1.6)}
PADS = {"hop": Pad("fire", "jet"), "crossfeed": Pad("toggle", "radio")}


def setup(cube):
    x,y,z = cube.xyz01.T
    front = z>.5
    post = np.flatnonzero(cube.posts)
    pad = np.flatnonzero(~cube.posts & (y<.5))
    sky = np.flatnonzero(~cube.posts & (y>.5))
    # Measure the distance down both branches from each landing site.
    d = np.where(abs(x-.5)<abs(z-.5), np.minimum(x,1-x)+(z<.5), 1-z)
    return dict(score=Score(), hero=Hero("voice",285,705), post=post, pad=pad, sky=sky,
                d=d, x=x, y=y, z=z, lip=(y<.035)|(y>.965), front=front, right=x>.5, wire=cube.diagonals,
                noise=cube.rng.random(cube.n).astype(np.float32), t=0., k=9., snap=9.,
                hop=9., call=9., sign=1, pitch=.5, n=0, landing=0, bass=0.)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(t=0.,k=9.,snap=9.,hop=9.,call=9.,n=0,landing=0,bass=0.,hero=Hero("voice",285,705))
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for key in ("t","hop","call","snap","k"):
        v[key]+=b
    if e.kick or s.drop:
        v["k"]=0.
    if e.snap:
        v["snap"]=0.
    if f.pad["hop"].pressed:
        v["hop"]=0.
    if h.note:
        v.update(call=0.,sign=-v["sign"],pitch=h.pitch)
    if s.drop:
        v.update(n=e.beats, landing=s.drops)
        if f.track and f.track.phrase:
            seq=f.track.phrases
            v["landing"]=sum(p.kind=="chorus" and (j==0 or seq[j-1].kind!="chorus")
                             for j,p in enumerate(seq) if p.time<=f.track.elapsed)
    n=e.beats-v["n"]
    t,k,snap=v["t"],v["k"],v["snap"]
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.14))
    low=v["bass"]
    hot=min(1.,max(0.,(11-s.since)/3))
    go=max(hot,s.drive)
    burn=max(hot,s.storm*go)
    split=(n//8%2==1) ^ f.pad["crossfeed"].active
    approach=min(1.,max(0.,s.togo/8))
    power=s.light*(.28+.72*approach)*(.72+.24*hot)*min(1.,.22+3*f.energy)
    def draw(i,name,w):
        j=np.flatnonzero(w>.035)
        if j.size:
            ix,amp=i[j],w[j].astype(np.float32)
            for channel,scale in enumerate(c[name]):
                rgb[ix,channel]+=scale*amp

    # Nose down through the last eight beats, with a late braking impulse.
    i=v["post"]
    y,r,fore=v["y"][i],v["right"][i],v["front"][i]
    side=np.where(r,1.,-1.).astype(np.float32)
    lag=(v["landing"]==2)*r*1.5
    age=s.since-lag
    drift=.39+.15*np.cos(t*.43+side*(.18+1.1*split))
    if approach<1 and not hot:
        drift=.23+.44*(1-(1-approach)**3)+0*side
    fall=.105+.15*(np.clip(1-age/1.6,0,1)**2)
    lift=np.sin(np.pi*min(v["hop"]/3,1))**2*.51
    if v["landing"]>=3 or s.scene%3==1:
        lift+=burn*.29*np.sin(np.pi*np.clip((age%8-2)/4,0,1))**2
    base=drift*(1-burn)+fall*burn+lift+f.knob["hover"]+.13*low*go
    base+=.075*e.thump*go*np.where(split,side,1)
    base=np.clip(base,.075,.73)
    u=y-base
    length=.34+.12*burn
    hull=(u>0)&(u<length)&(abs(u-length+.12)>.034)
    fin=(abs(u-length-.02)<.066)&(np.cos(140*u+side*e.air*6)>-.12)
    draw(i,"tank",fore*hull*~((side==v["sign"]) & (abs(u-.095-.18*v["pitch"])<.063) & (h.level>.27))*(.45+.22*burn+.12*e.thump))
    draw(i,"radio",fore*fin*(.52+.46*e.air))
    # Engine bells and the blue core. Rear towers show the falling range marks,
    # then a rising wake of ice crystals from each pad.
    plume=np.clip(1+u/(.038+(.05+.17*low+.11*e.thump)*go*f.knob["thrust"]+.32*hot),0,1)*(u<0)
    draw(i,"jet",fore*plume*(.48+.62*go))
    draw(i,"core",fore*(abs(u)<.034)*(.48+.52*go))
    trail=(y+.09*t+.08*side)% .25
    draw(i,"fuel",~fore*(trail<.025+.015*low)*(.29+.28*go))
    steam=(y-.26*t+.05*side+.07*v["noise"][i])%.38
    draw(i,"tank",~fore*(steam<.083)*burn*(1-y)*.76)

    # When the legs open, the two exhaust fans bend around the feet.
    i=v["pad"]
    d=v["d"][i]
    reach=(.056+.17*low*go+.23*burn+.076*e.thump*go)*f.knob["thrust"]
    rim=abs(d-reach)
    draw(i,"fuel",(d<reach)*((v["lip"][i]&~v["wire"][i])| (hot>.65))*(.25+.35*go))
    draw(i,"jet",(rim<.033)*(d>.09)*(.45+.46*go))
    draw(i,"radio",v["wire"][i]*v["front"][i]*np.clip(s.since*2,0,1)*burn*.88)
    wave=.03+1.75*k
    draw(i,"core",(abs(d-wave)<.069)*go*max(0.,1-k)*.94)
    if hot:
        shock=abs(d-np.clip((s.since-(v["right"][i]*(v["landing"]==2)*1.5))*.63,0,1.7))
        draw(i,"jet",(shock<.164)*hot)
    # Clap opens the two grid fins out from the roof corners. The far pair
    # reply from the opposite end on alternate groups of sixteen.
    i=v["sky"]
    d=v["d"][i]
    a=1.5-d if n//16%2 else d
    draw(i,"jet",(abs(a-snap*1.7)<.109)*max(0.,1-snap)*(.28+.65*go))
    marker=(np.cos(27*d+t*.9)> .60)&(d<.41+.42*go)&v["lip"][i]&~v["wire"][i]
    draw(i,"fuel",marker*(.31+.38*e.air))
    rgb*=power

    # A voice packet on the front crossbar and a responding band on the rocket.
    q=min(1.,v["call"]/(.46+.48*v["pitch"]))
    point=.5+v["sign"]*(q-.5)*.84
    voice=max(np.exp(-v["call"]/.55),h.level)
    strength=s.hero_light*min(1.,.18+f.energy*3)
    call=abs(v["x"][i]-point)+(v["z"][i]<.86)
    draw(i,"radio",(call<.048+.055*voice)*v["front"][i]*(.32+.58*voice)*strength)
    draw(i,"core",(call<.023)*v["front"][i]*voice*strength)
    band=abs(u-.095-.18*v["pitch"])<.063
    draw(v["post"],"radio",fore*band*(side==v["sign"])*voice*strength)
