"""The elephant tries to tiptoe. Bass bends roll its weight between four
pleated legs, each kick plants ivory toes and sends a dent out along
the floor. The trunk sniffs along the front lintel and curls down a cheek
for a bun. A clap fans its ears. On the first drop it sneezes a blue jet,
then a double fountain, then a shower that runs back down its legs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Elephant", "artist": "Sammy Virji", "bpm": 130.0, "seconds": 243}
SWATCHES = {"hide":"#8584ac", "bun":"#ff972d", "ear":"#ed6879",
            "toe":"#ffebbe", "water":"#0079ff", "foam":"#74faff"}
KNOBS = {"reach":Knob(1,.45,1.4), "pressure":Knob(1,.5,1.6)}
PADS = {"sneeze":Pad("fire","water"), "flap":Pad("hold","ear")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    leg = np.flatnonzero(cube.posts)
    foot = (x>0).astype(int) + 2*(z<0)
    floor = np.flatnonzero((cube.rails | cube.corners) & (y<0))
    roof = np.flatnonzero(cube.rails & (y>0) & (np.abs(x)>.78) & ((y>.89)|(np.abs(x)>.89)))
    # Signed distance from the bridge of the nose, following both cheeks.
    front = np.flatnonzero((z>.89) & (cube.posts | (y>0)))
    arc = np.where(cube.posts, np.sign(x)*(1.72-y), x)[front]
    arms = (np.abs(x)+np.abs(y)+np.abs(z))
    water = np.where(y>.74, np.abs(x)+.96-z, 2.86-y-z)
    water = np.where((y<-.74)&~cube.posts, 3.86-np.abs(x)+.96-z, water)
    return dict(hero=Hero("bass",48,255), call=Hero("lead",288,560), score=Score(),
                x=x,y=y,z=z, leg=leg, floor=floor, roof=roof, front=front, arc=arc,
                foot=foot[leg], toe=(arms[floor]>2.55)&~cube.diagonals[floor],
                gap=a.gaps[floor][:,[1,5,0,4]].astype(np.float32)*2,
                splash=water.astype(np.float32), grain=a.grain, lane=a.lane.astype(np.float32),
                clock=0.,weight=np.zeros(4,np.float32),step=0,plant=0,age=9.,
                curl=.3,side=1,flap=9.,trumpet=9.,spray=99.,start=0,hit=0,drop=0)


def paint(rgb, i, tone, level):
    j = np.flatnonzero(level>.01)
    rgb[i[j]] += level[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",48,255), call=Hero("lead",288,560),
                 clock=0.,age=9.,flap=9.,spray=99.,trumpet=9.,start=0,drop=0,hit=0)
        v["weight"].fill(0)
    h,call = v["hero"],v["call"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    call.hear(f.audio,e,f.dt,s.span)
    for key in ("clock","age","flap","trumpet","spray"):
        v[key] += b
    if s.drop:
        v.update(start=e.beats,drop=s.drops,side=1,step=0)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["drop"] = sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                            for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.05)
    n = e.beats-v["start"]
    act,flip = (s.scene+v["drop"])%3, n//8%2
    if s.drop or f.pad["sneeze"].pressed:
        v["spray"]=0.
    blast = max(0.,min(1.,(10-v["spray"])/2))
    go = max(s.drive,blast)
    t = v["clock"]
    if h.note or (h.on and abs(h.pitch-v["hit"])>.18):
        v["step"] += 1
        v["hit"] = h.pitch
    order = ((0,3,1,2),(1,0,2,0,1,3),(0,1,3,2))[act]
    foot = order[v["step"]%len(order)] ^ flip
    if e.kick or s.drop:
        v.update(plant=foot,age=0.)
    if e.snap or s.drop:
        v["flap"]=0.
    if call.note:
        v["trumpet"]=0.
        v["side"] *= -1
    load = np.zeros(4,np.float32)
    load[foot]=.48+.52*h.level
    load[foot^3]=.3*go
    v["weight"] += (load-v["weight"])*(1-np.exp(-b/.14))
    k=v["age"]
    # Each concertina shortens from the knee, the far pair lift in opposition.
    i=v["leg"]
    w=v["weight"][v["foot"]]
    up=(v["y"][i]+.78)/1.56
    near=(v["z"][i]>0)
    rise=(1-w)*(.18+.12*np.sin(2.6*t+v["foot"]*2))*(.45+.55*go)
    shin=(up-rise)/(.74+.23*w)
    folds=shin*(4+act)+.14*np.sin(3*t)+.32*h.pitch
    hide=(shin>=0)&(shin<1)&(np.abs(folds-np.rint(folds))<.155+.07*w) & (near | (v["lane"][i]<.45))
    paint(rgb,i,c["hide"],hide*(.32+.43*go+.38*w)*np.where(near,1.,.26+.4*go))
    paint(rgb,i,c["toe"],(shin>=0)*(shin<.085)*(.24+.54*w+.25*e.thump))
    paint(rgb,i,c["bun"],(np.abs(shin-.72+.35*h.pitch)<.08)*w)
    # Footfall and a travelling depression with an empty centre.
    i=v["floor"]
    d=v["gap"][:,v["plant"]]
    stamp = np.maximum(0.,1.-k*1.35)
    paint(rgb,i,c["toe"],v["toe"]*(d<.38)*stamp)
    sag=np.abs(d-.19-1.75*k)
    paint(rgb,i,c["bun"],(sag<.19+.10*e.rumble)*max(0.,1.-k*.85)*(.34+.65*go))
    dent=np.minimum(v["gap"][:,foot],v["gap"][:,foot^3]+.18)
    paint(rgb,i,c["hide"],(dent<.19+.4*e.rumble)*(~v["toe"])*(.24+.52*go))
    # The side rims swing out and fold back, a short delay between ears.
    i=v["roof"]
    lag=(v["x"][i]>0)*(.13 if flip else -.09)
    swing=np.clip(v["flap"]-lag,0,1)
    flap=np.maximum(np.sin(np.pi*swing**.65),float(f.pad["flap"].held))
    depth=.79-v["z"][i]
    paint(rgb,i,c["ear"],((depth<1.48*flap)&(depth>1.48*flap-.68))*(.35+.58*go))
    paint(rgb,i,c["toe"],(np.abs(depth-1.48*flap)<.12)*flap)
    # Before the sneeze the trunk is drawn up tight.
    tension=max(0.,1-s.togo/12)
    sniff=.62+.26*np.sin(t*.84)+.95*call.level+.35*h.pitch
    reach=min(2.33,sniff*f.knob["reach"])*(1-.86*tension)
    v["curl"] += (reach-v["curl"])*(1-np.exp(-b/.26))
    i=v["front"]
    u=v["arc"]*v["side"]
    tip=v["curl"]*(1-.8*blast)
    trunk=(u>-.14)&(u<tip)
    rib=np.cos(22*(u-tip))
    paint(rgb,i,c["hide"],trunk*(.58+.4*rib)*(rib>-.58))
    paint(rgb,i,c["bun"],(np.abs(u-1.75)<.13)*(tip<1.58)*(.48+.3*e.air))
    rgb *= s.light*(1-.76*tension)*(1-.35*call.level)
    paint(rgb,i,c["toe"],(np.abs(u-tip)<.14+.07*call.level)*s.hero_light*(.62+.45*np.exp(-v["trumpet"]/.36)))
    # On later choruses the blast forks, then breaks into falling streams.
    wet=max(blast,.77*s.storm if v["drop"] and s.calm<3 else 0.)
    if wet>.06:
        age=v["spray"]
        a=v["splash"]
        speed=f.knob["pressure"]
        if v["drop"]==1 and age<8:
            a=a+.56*(v["x"]<0)
        elif v["drop"]>=3 or n//16%2:
            a=a+.82*v["lane"]+.31*np.sign(v["x"])
        gap=(2.05*age*speed-a+.48)
        wave=gap/(2.05 if act==1 else 1.62)
        tail=(wave-np.floor(wave))
        jet=(gap>0)*(tail<.105+.045*e.rumble+.09*blast)*(1.18-1.2*tail)
        power=np.where(v["z"]>.35,1.,.5*blast)*wet
        rgb *= (1-.77*jet*wet)[:,None]
        rgb += (jet*power)[:,None]*c["water"]
        rgb += ((tail<.055)*(gap>0)*power*(.32+.66*(v["grain"]>.44)))[:,None]*c["foam"]
    rgb *= min(1.,.16+3*f.energy)
