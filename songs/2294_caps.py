"""Cap. A strip of red paper ratchets up a front post. The bass pulls
more strip off the reel, the kick works the hammer and the lead picks
out a cap to spit yellow and leave a smoking hole. In the break only a
few unspent caps hang from the hammer. One blow tears the whole strip
around the frame. Next time the tear runs both ways and the ends collide."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Cap", "artist": "Enzo is Burning", "bpm": 130.0, "seconds": 199}
SWATCHES = {"paper": "#ff1004", "spent": "#91000b", "pop": "#ffbf13", "smoke": "#e0d6bc"}
KNOBS = {"feed": Knob(1.,.52,1.48), "powder": Knob(1.,.35,1.7)}
PADS = {"rip": Pad("fire","paper"), "double": Pad("toggle","pop")}
CAPS = 20


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Five caps on each edge, including the two half caps at the joins.
    i = np.flatnonzero((cube.posts|cube.corners|(cube.rails & (abs(x)<abs(z))))&(z>0))
    u,w = x[i],y[i]
    r = np.maximum(abs(u),abs(w))
    a = np.where(abs(u)>abs(w),np.where(u<0,1+w/r,5-w/r),
                 np.where(w>0,3+u/r,7-u/r))*2.5
    lane = (r-abs(z[i]))*5
    j = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    return dict(hero=Hero("lead",320,630),score=Score(),face=i,along=a,lane=lane,
                depth=j,z=z[j],top=y[j]>0,right=x[j]>0,grain=cube.rng.random(len(j)),
                back=np.flatnonzero(cube.posts & (z<0)),y=y,x=x,
                t=0.,slot=-1,low=0.,aim=0.,feed=0.,start=0,turn=1,
                kick=8.,snap=8.,note=9.,pitch=.5,tear=99.,two=False,at=2,shots=[])


def add(rgb,i,tone,l):
    j = np.flatnonzero(l>.015)
    if j.size:
        rgb[i[j]] += tone*l[j,None]


def wrap(a):
    return a-CAPS*np.rint(a/CAPS)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,630),shots=[],kick=8.,snap=8.,note=9.,
                 tear=99.,start=0,aim=0.,feed=0.,two=False,slot=-1,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,two=s.drops%2==0,aim=0.,feed=0.,shots=[])
        if f.track and f.track.phrase:
            v["two"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))%2==0
    if s.drop or f.pad["rip"].pressed:
        v["tear"] = 0.
    else:
        v["tear"] += db
    age = v["tear"]
    v["t"] += db
    n = e.beats-v["start"]
    answer = n//8%2
    way = 1-2*(n//16%2)
    act = (n//32+int(v["two"]))%4
    twin = v["two"] ^ f.pad["double"].active
    blast = max(0.,min(1.,(10-age)/2))
    go = max(s.drive,blast)
    bass = min(1.,max(e.rumble,f.audio.bass))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["snap"] = 0. if e.snap else v["snap"]+db
    k,snap = v["kick"],v["snap"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    slot = int(4*phase)
    if slot!=v["slot"] and slot and bass>.16:
        v["low"] += way*bass*.54*go
    v["slot"] = slot
    if e.snap:
        v["turn"] *= -1
    if e.beat and go>.33:
        v["aim"] += way*(2 if act==2 and answer else 1)
    v["feed"] += (v["aim"]-v["feed"])*(1-np.exp(-db/.085))
    i,a = v["face"],v["along"]
    v["note"] += db
    # Read the pitch as an address along the strip. Repeated notes
    # still hit distinct caps, even when the paper has stopped moving.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.28):
        v["note"],v["pitch"] = 0.,h.pitch
        cap = (1+round(h.pitch*7)) if not answer else (14-round(h.pitch*7))
        if cap==v["at"]:
            cap += way
        v["at"] = cap
        v["shots"] = v["shots"][-3:]+[[cap,0.,v["turn"]]]
    # The old strip curls over the rail, progressively longer as the
    # bass comes up. The return run is a shorter loose tail.
    roller = 4.1 if not answer else 10.9
    reach = (3.75+1.91*go+1.55*bass)*f.knob["feed"]
    end = wrap((a-roller)*(-1 if answer else 1))
    tail = abs(wrap(a-roller-10.-1.3*np.sin(v["low"])))
    paper = (end<1.45)&(end>1.45-reach)
    if act==1 or act==3:
        paper |= (abs(wrap(a-7.5))<1.8)
    paper |= (tail<.86+.95*go)
    u = a-v["feed"]
    local = abs(u-np.rint(u))
    # Powder circles have a curved shoulder across the different strips.
    size = (.161+.047*bass)*f.knob["powder"]
    hole = local**2+.043*v["lane"]**2 < size**2
    red = (local<.412)&~hole
    fire = np.zeros_like(a)
    if age<10:
        # Rip open at the left foot, then snap into four-beat lengths.
        # In the reprise the opposing tears meet on the far diagonal.
        dist = abs(wrap(a)) if twin else a
        travel = age*(5 if twin else 6.25)
        paper |= dist<2.+travel
        gap = wrap((dist-travel)*(2 if twin else 1))
        fire = np.clip((2.3-abs(gap))*1.2,0,1)*blast
        if age>3.25:
            paper &= (abs(gap)<6.8)|(abs(wrap(a-roller))<2)
    if age>10 and s.togo<12:
        # Wind in the free end until only the loaded chamber remains.
        paper &= abs(wrap(a-roller)) < 1.1+.42*s.togo
    strength = .63+.28*go+.22*blast
    add(rgb,i,c["paper"],paper*red*strength)
    add(rgb,i,c["spent"],(~paper)*red*(abs(wrap(a-17.5))<.64+.86*bass)*(act==2)*(.55+.36*go))
    # Hammer crosses the top rail to bite into the loaded square. A
    # clap flings the loose end down the other side in torn pieces.
    head = roller+(1 if not answer else -1)*min(3.3,k*4.8)
    hit = abs(wrap(a-head))
    add(rgb,i,c["pop"],(hit<1.24)*max(0.,1.08-k)*(.42+.58*go))
    add(rgb,i,c["smoke"],(hit<.4)*max(0.,1-k*1.7)*go)
    scrap = abs(wrap(a-7.5-v["turn"]*min(7.,snap*8)))
    add(rgb,i,c["paper"],(scrap<1.55)*(local>.13)*max(0.,1-snap)*go)
    add(rgb,i,c["smoke"],(scrap<.73)*max(0.,1.09-snap)*go)
    # Bass unreels two coils down the sides. On the offbeat the
    # perforations stand out on the top pair instead.
    j,z,top = v["depth"],v["z"],v["top"]
    spool = 2.85*z-v["low"]+v["right"]*.43
    red_side = abs(spool-np.rint(spool))
    hat = max(0.,1-abs(phase-.51)*5.2)*min(1.,3.8*e.air)
    depth = z>.64-1.04*bass-.41*blast
    add(rgb,j,c["paper"],(~top)*depth*(red_side<.205)*(.35+.64*bass)*go)
    add(rgb,j,c["pop"],top*(red_side<.135)*hat*(.53+.44*go))
    add(rgb,j,c["spent"],top*(abs(z-.4*v["turn"])<.18)*(v["right"]==bool(answer))*go*(.54+.46*bass))
    if snap<1.6:
        smoke = abs(z-.94+1.09*snap-.31*v["grain"])<.34
        add(rgb,j,c["smoke"],smoke*top*go*max(0.,1-snap*.62))
    if blast or (act==3 and go>.6 and answer):
        j = v["back"]
        bits = v["y"][j]*2.5+v["feed"]*np.sign(v["x"][j])
        add(rgb,j,c["paper"],(abs(bits-np.rint(bits))<.18)*(.47+.39*blast))
    if blast:
        # Black wake behind each ripping edge.
        rgb[i[(gap<-2.) & (gap>-4.4)]] *= .08
    rgb *= s.light*(.15+.85*min(1.,max(0.,s.togo/8)))
    if blast:
        add(rgb,i,c["pop"],fire)
        add(rgb,i,c["smoke"],fire*hole)
    # Each shot leaves its own curl and a punched-out black centre.
    for shot in v["shots"]:
        pos,life,direction = shot
        trail = wrap(a-pos-direction*(1.7*life+.32*np.sin(5*life)*v["lane"]))
        cloud = np.clip((.83-.27*life-abs(trail))*4,0,1)
        add(rgb,i,c["smoke"],cloud*max(0.,.57-.32*life)*s.hero_light)
        if life<.8:
            rim = abs(wrap(a-pos))
            heat = max(0.,1-life/.8)
            rgb[i[rim<.27]] *= 1-heat
            add(rgb,i,c["pop"],((rim>.27)&(rim<1.2))*heat*s.hero_light*1.3)
        shot[1] += db
    v["shots"] = [q for q in v["shots"] if q[1]<1.8]
    rgb *= min(1.,.23+3.2*f.energy)
