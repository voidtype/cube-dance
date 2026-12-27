"""Corposant in a Crookes tube. Violet current clings to one strand of
the overhead rail, then a rosy rope breaks up into motionless pink discs.
Every whistle strikes a longer arc across the airless space between them.
A black front swallows the discharge. On impact, phosphor records the
shadow of a cross, cut clean through the green glass. The sub ratchets it
round, each snare reverses polarity. On the return two shadows counterspin.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Corposant", "artist": "The Upbeats", "bpm": 172.0, "seconds": 318}
SWATCHES = {"corona": "#710aff", "neon": "#ff4eb2", "spark": "#ffe1f9",
            "radium": "#13fa86", "bottle": "#05a784"}
KNOBS = {"vacuum": Knob(1,.45,1.65), "shadow": Knob(1,.45,1.5)}
PADS = {"strike": Pad("fire","spark"), "X ray": Pad("hold","radium")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    rail = np.isin(a.edge,(3,7,9,11)) & ~a.corner
    face = ~rail & (z>0)
    # Four glass tubes. The coordinate runs from electrode to electrode.
    horizontal = abs(y)>abs(x)
    pos = np.where(horizontal,x,y)
    angle = (np.arctan2(y,x)*(2/np.pi)).astype("f")
    return dict(score=Score(),call=Hero("lead",340,415),sub=Hero("bass",40,115),
                near=np.flatnonzero(face),rear=np.flatnonzero(~rail & ~face),
                leads=np.flatnonzero(rail),top=horizontal & (y>0),foot=horizontal & (y<0),
                side=np.sign(x),u=pos,spin=angle,z=z,lane=a.lane.astype("f"),
                grain=a.grain,high=(y>0), t=0.,start=0,
                strikes=0,polarity=1,kick=9.,snap=9.,age=8.,arm=1,heat=0.,
                target=0.,angle=0.,free=0.,second=False,pump=0.)


def light(rgb,idx,col,w):
    p = np.flatnonzero(w>.009)
    if p.size:
        m,level = idx[p],w[p].astype("f")
        for j in range(3):
            rgb[m,j] += col[j]*level


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(call=Hero("lead",340,415),sub=Hero("bass",40,115),
                 start=0,strikes=0,polarity=1,kick=9.,snap=9.,age=8.,heat=0.,
                 target=0.,angle=0.,free=0.,second=False,pump=0.,t=0.)
    h = v["call"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    bass = v["sub"].hear(f.audio,e,f.dt,s.span)
    v["t"] += dt
    t = v["t"]
    if s.drop:
        later = s.drops>1 or (f.track and any(p.kind=="down" and p.time<(f.track.elapsed or 0) for p in f.track.phrases))
        v.update(start=e.beats,second=bool(later),angle=.5 if later else 0.,target=.5 if later else 0.,free=0.)
    n = e.beats-v["start"]
    way = 1-2*(n//8%2)
    twin = v["second"]
    act = (s.scene+2*int(twin))%4
    if e.snap:
        v["polarity"] *= -1
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["age"] += dt
    if h.note or f.pad["strike"].pressed:
        v.update(age=0.,arm=-v["arm"],strikes=v["strikes"]+1)
    v["heat"] = max(np.exp(-v["age"]/.48),h.level*.82)
    strike = v["heat"]
    impact = min(1.,max(0.,(12-s.since)/4))
    go = max(impact,s.drive)
    # Even under a sustained sub the pitch shifts the bore of the tube.
    v["pump"] += (bass.level-v["pump"])*(1-np.exp(-dt/.14))
    low = v["pump"]
    if bass.note and s.since>1:
        v["target"] += way*(.125 if act<2 else .25)
    v["angle"] += (v["target"]-v["angle"])*(1-np.exp(-dt/.18))
    v["free"] += dt*(.045+.135*low)*way
    rot = v["angle"] + (v["free"]*(1 if act in (1,3) else .56)+.08*low*way)
    hot = max(impact,float(f.pad["X ray"].held),min(1.,s.storm*1.55) if s.drops else 0.)
    dry = 1-hot
    press = min(1.,t/34)*f.knob["vacuum"]
    alive = min(1.,f.energy*3.5+.09)
    k,clap = v["kick"],v["snap"]
    # Cathode and anode are on the near truss. The long discharge starts
    # on top. When the gas thins, all four edges show stationary striations.
    i = v["near"]
    u,top,foot,x,lane = (v[a][i] for a in ("u","top","foot","side","lane"))
    wall = ~(top|foot)
    # Pump out the gas in three steps. The returning tube is already hot.
    start = 1. if s.drops else min(1.,t/44)
    if dry>.02:
        coils = abs(np.sin(6*u+5*lane+1.8*t))
        wire = top & (coils < .39+.46*min(1.,press))
        light(rgb,i,c["corona"],wire*dry*(.75+.25*v["grain"][i]))
        count = 3 if n//16%2 else 4
        ribs = abs(u*count-np.rint(u*count))
        panes = (ribs<.11+.09*low) & (top | (wall & (start>.4)) | (foot & (start>.8)))
        fade = np.clip((1.2-u-2.45*e.lift**5)*7,0,1)
        light(rgb,i,c["neon"],panes*dry*fade*min(1.,press*1.6)*(.58+.35*low))
        # One blue cathode, a pink anode. They change ends on each snap.
        end = np.clip((abs(u)-.61-.14*low)*10,0,1)*wall
        light(rgb,i,c["corona"],end*start**2*dry*(.52+.36*(x==v["polarity"])))
    if hot>.02:
        # A projected cross takes four clean bites out of the front. The
        # remaining phosphor is brightest just beside the shadow's edge.
        a = v["spin"][i]
        shift = .16*np.sin(.44*t) if act==1 else 0.
        q = a-rot-shift*x
        d = abs(q-np.rint(q))
        if twin or act==3:
            q2 = a+rot+.25*(n//16%2)
            d = np.minimum(d,abs(q2-np.rint(q2)))
        cut = (.18+.12*low-.05*impact)*f.knob["shadow"]*(.66 if twin or act==3 else 1.)
        edge = np.clip((d-cut)*35,0,1)
        light(rgb,i,c["radium"],edge*hot*(.55+.22*impact+.12*low))
        light(rgb,i,c["spark"],edge*(d<cut+.052)*hot*(.44+.32*e.thump))
        # The projection passes right through to the far plate.
        j = v["rear"]
        a = v["spin"][j]+rot
        gap = abs(a-np.rint(a))
        light(rgb,j,c["bottle"],(gap>.34)*(gap<.40+.035*impact)*hot*.54)
    # Plunger on the foot. On the kick the charge squeezes into the
    # centre, then springs back up both posts, leaving a black gap.
    r = np.where(foot,abs(u),np.where(wall,2+u,4.))
    along = .84-1.65*k if k<.5 else (k-.5)*2.45
    piston = np.clip(1.5-abs(r-along)*3.6,0,1)*max(0.,min(1.,(1.65-k)*1.5))
    light(rgb,i,c["neon"],piston*(.32+.57*go)*start)
    # A snare breaks the current on one post and a violet discharge
    # races up the other one, straight through the shadow.
    across = u*v["polarity"]*x if n//16%2 else u*way
    jolt = wall*np.clip(1.5-abs(across+1-2.1*clap)*3,0,1)*max(0.,1-.74*clap)
    light(rgb,i,c["corona"],jolt*(.55+.63*go)*start)
    j = v["leads"]
    z = v["z"][j]
    field = abs(1.6*z+.16*way-np.rint(1.6*z+.16*way))
    light(rgb,j,c["corona"],(field<.095)*(.29+.51*low)*go*(v["side"][j]==v["polarity"]))
    light(rgb,j,c["radium"],(abs(z-1+1.7*k)<.20)*hot)
    light(rgb,j,c["neon"],(field<.065)*v["high"][j]*min(1.,2*e.air))
    rgb *= s.light*(.11+.89*min(1.,max(0.,s.togo/8)))*(1-.18*h.shine)
    # One arc per whistle. Each starts at the other end. The plasma
    # behind it remains pink for the duration of the tone.
    head = min(1.,v["age"]*2.15)
    u0 = u*v["arm"]
    to = -1+1.87*head
    arc = top & (u0<to+.34) & (u0>to-.34-.69*h.level)
    if hot>.5 and v["strikes"]%2:
        arc |= foot & (abs(-u0-to)<.45)
    light(rgb,i,c["spark"],arc*strike*s.hero_light)
    light(rgb,i,c["neon"],top*(abs(u0-to)<.54)*max(.22,strike)*s.hero_light)
    rgb *= alive
