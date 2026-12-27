"""One Last Time. A pair of hide bellows keeps trying to save one cherry coal.
Every syllable blows it up the right post. Between breaths it falls, twice
almost to the grate. The kick closes the jaws and the bass cracks the coals.
At the chorus the ember turns white and rose fire stands up to the rafters,
where a clap blows it sideways. The last squeeze sets both jambs alight.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "One Last Time", "artist": "Ariana Grande", "bpm": 125.0, "seconds": 197}
SWATCHES = {"hide":"#b44113", "cherry":"#ff0026", 
            "rose":"#ff4872", "gold":"#ff972f", "coal":"#fff1d9"}
KNOBS = {"breath":Knob(1,.45,1.6), "draught":Knob(1,.35,2.)}
PADS = {"squeeze":Pad("fire","gold"), "rekindle":Pad("fire","rose")}


def setup(cube):
    g = Place(cube)
    x,y,z = cube.xyz.T
    # The front right jamb continues under the lintel and along the hearth.
    lintel = cube.rails & (y>0)
    hearth = cube.rails & (y<0)
    post = cube.posts
    corner = cube.corners
    u = np.where(abs(x)<1.,x,z)
    return dict(score=Score(),hero=Hero("voice",305,1020),
                lane=g.lane.astype("f"),grain=g.grain, x=x,y=y,z=z,
                p=np.flatnonzero(post), r=np.flatnonzero(lintel),
                b=np.flatnonzero(hearth), j=np.flatnonzero(corner),
                u=u, front=np.where(z>.95,1.,np.where(z<-.95,.058,.205)).astype("f"),
                speed=0., height=-.84, kick=8., clap=8., heat=0., beat=0,
                note=8., wind=0., low=0., blaze=99., chorus=0, flip=1, fire=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(speed=0.,height=-.84,kick=8.,clap=8.,heat=0.,beat=0,note=8.,
                 low=0.,blaze=99.,chorus=0,flip=1,fire=0.,hero=Hero("voice",305,1020))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["blaze"] += dt
    if s.drop or f.pad["rekindle"].pressed:
        v.update(blaze=0.,beat=0,heat=1.,speed=3.4,height=-.8)
        if s.drop:
            v["chorus"] = s.drops
            if f.track and f.track.phrase:
                v["chorus"] = sum(q.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                                  for k,q in enumerate(f.track.phrases) if q.time<=(f.track.elapsed or 0)+.1)
    elif e.beat:
        v["beat"] += 1
    n,age = v["beat"],v["blaze"]
    act = (n//32)%4
    last = v["chorus"]>=3
    burst = min(1.,max(0.,(13-age)/4))
    go = max(s.drive,burst)
    playing = min(1.,f.energy*3)
    v["kick"] = 0. if e.kick or f.pad["squeeze"].pressed or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    if e.snap:
        v["flip"] *= -1
    v["note"] += dt
    # The singer supplies the air. Long notes suspend the coal. A gap lets it fall.
    if h.note or f.pad["squeeze"].pressed:
        v["note"] = 0.
        v["speed"] = max(v["speed"],(.78+1.1*h.pitch)*f.knob["breath"])
    voice = max(h.level,np.exp(-v["note"]/.42))
    v["heat"] += (voice-v["heat"])*(1-np.exp(-dt/.66))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.19))
    low = v["low"]
    pump = np.exp(-v["kick"]/.4)
    clap = np.exp(-v["clap"]/.49)
    # Two false starts in the approach. The hinges close and the air runs out.
    hollow = max(0.,1-abs(s.togo-19)/3,1-abs(s.togo-10)/2.5)
    v["speed"] += dt*(-1.65+1.27*h.level-2.9*hollow-.86*v["speed"])
    v["height"] = np.clip(v["height"]+v["speed"]*dt,-.85,.88)
    if v["height"]>=.88:
        v["speed"] = -.45
    coal = v["height"]
    v["wind"] += dt*(.6+go+low*.44)*f.knob["draught"]
    t = v["wind"]
    target = max(burst,go*(.12+.42*s.storm+.25*v["heat"]))*(1-.79*hollow)
    v["fire"] += (target-v["fire"])*(1-np.exp(-dt/(.19 if target>v["fire"] else 1.3)))
    fire = v["fire"]
    # The grate. Bass opens black splits in the coals. Each kick sends a
    # pressure front from the hinge on the left to the air hole on the right.
    b = v["b"]
    u = v["u"][b]
    path = u if n//16%2==0 else -u
    seam = np.sin((8+2*act)*u+.9*np.sin(3*u+t*.51)+.7*v["lane"][b])
    bed = (seam<-.14+.34*low)*v["front"][b]*(.34+.48*low+.26*burst)
    bellows = np.clip(1.3-abs(path+1.-min(2.5,v["kick"]*3.3))*2.8,0,1)
    rgb[b] = bed[:,None]*c["cherry"] + (bellows*(.18+.59*go+.23*burst)*v["front"][b])[:,None]*c["gold"]

    # Two copper-edged slats on the left, tilted by staggering the truss rods.
    p = v["p"]
    x,y,z,lane = (v[k][p] for k in ("x","y","z","lane"))
    gap = .71-.48*pump-.18*v["heat"]+.07*np.sin(.82*t)
    tilt = .12*np.sign(abs(x)-1.15)
    rim = abs(abs(y)-gap-tilt)
    jaw = (rim<.127+.056*go)&(x<0)
    depth = v["front"][p]
    leather = jaw*depth*(.79+.29*pump)
    posts = leather[:,None]*c["hide"]+(leather*(rim<.046))[:,None]*c["gold"]
    # Broad tongues with hollow centres, trailing shorter flickering tips
    # on adjacent rods. Each side has its own draught after the final squeeze.
    both = last or act==2 or (act==3 and n//8%2)
    length = (.29+1.74*fire+.41*low+.31*pump)
    top = -1.+length+.25*np.sin(3.7*lane+t*2.7+x)
    if not both:
        top = np.where(x>0,top,-.96+.61*low)
    flick = np.sin(6*y-3.8*t+5*lane+1.3*np.sin(t+4*y))
    tongue = (y<top)&(flick<-.22+.5*fire)
    reach = np.clip(1.1*(top-y),0,1)
    hot = tongue*depth*reach*(.08+.83*fire)
    posts += hot[:,None]*c["rose"]
    posts += (hot*(flick<-.68)*(.32+.52*pump))[:,None]*c["gold"]
    if age<2.5:
        blaze = (x>0)|(last & (x<0))
        posts += (blaze*depth*(y<-.75+age*5)*min(1.,2.5-age)*.8)[:,None]*c["rose"]
    rgb[p] = posts

    # Clap curls the flame under the lintel. Hats leave a scatter of fly ash.
    r = v["r"]
    run = v["u"][r]*v["flip"]
    d = 1-run-v["clap"]*2.7
    roll = (d<.22)&(d>-.94)
    tip = (np.cos(5*run+2*t+v["lane"][r]*3)>.29)&(run>.61-1.52*fire)
    smoke = roll*min(1.,clap*2.5)*(.26+.48*go+.23*burst)
    spark = (v["grain"][r]>.89)*np.maximum(0.,np.sin(v["grain"][r]*125+3*t))
    roof = (tip*fire)[:,None]*c["rose"]+smoke[:,None]*c["gold"]
    roof += (spark*(.35+.63*e.air))[:,None]*c["coal"]
    rgb[r] = roof*v["front"][r,None]
    j = v["j"]
    upper = v["y"][j]>0
    right = v["x"][j]>0
    hit = ((v["x"][j]*v["flip"])>0)
    ribs = f.cube.diagonals[j]
    grate = ~upper & ((ribs & hit) | ((low>.56)&~hit & (v['z'][j]>1.26)))
    crown = upper & (right | both) & (ribs | (hit & (v['z'][j]>1.25)))
    corners = (grate*(.48+.39*low))[:,None]*c["cherry"]
    corners += (crown*(fire*.68+.26*clap))[:,None]*c["rose"]
    rgb[j] = corners*v["front"][j,None]
    dim = .21+.79*min(1.,max(0.,s.togo/9))
    rgb *= playing*(.65+.35*go)*s.light*dim
    # Cut a black pocket around the coal so that its centre always reads.
    gap = abs(y-coal)
    k = p[(x>0)&(z>0)]
    off = gap[(x>0)&(z>0)]
    size = .075+.116*voice+.10*burst
    dark = off<size+.11
    heart = np.clip((size-off)*19,0,1)
    glow = (off<size+.062)[:,None]*c["cherry"]+heart[:,None]*c["coal"]*(.035+.48*voice**3+.76*burst)
    rgb[k] = rgb[k]*(~dark)[:,None]+glow*s.hero_light*playing
