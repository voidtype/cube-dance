"""Off World. A rust storm blows behind a blue pressure house. Each pitched
bark sets a bright bolt in a pane. A seed pulses between the kick's roots.
The first breach blows the right roof seam out, the second splits both sides,
the third turns the house upside down. Air whistles away along the rafters.
Now the bolts are buds on a serrated vine, opening in the rhythm of the growl.
In the lull the glass knits back together around the last surviving seed.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Off World", "artist": "Teddy Killerz", "bpm": 170.0, "seconds": 346}
SWATCHES = {"oxide": "#ff4212", "glass": "#0875ff", "air": "#c2faff",
            "vine": "#00df52", "bud": "#c1ff2a"}
KNOBS = {"pressure": Knob(1, .45, 1.65), "leaves": Knob(1, .45, 1.55)}
PADS = {"vent": Pad("fire","air"), "overgrow": Pad("hold","vine")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    # Progress from the seed to the crown via either side of the front.
    # Use the same measure on the far panes, divided at the depth rails.
    depth = np.isin(a.edge, [3,7,9,11]) & ~a.corner
    u = np.where(np.abs(x)<np.abs(y), np.where(y<0, abs(x), 4-abs(x)), 2+y)
    u = (u + .05*np.sign(x)*a.lane).astype('f')
    return dict(score=Score(), hero=Hero("lead",285,680), bass=Hero("bass",45,210),
                near=np.flatnonzero(~depth & (z>0)), far=np.flatnonzero(~depth & (z<0)),
                rail=np.flatnonzero(depth), x=np.sign(x), y=y, z=z, u=u,
                lane=a.lane.astype('f'), grain=a.grain,
                time=0., kick=8., snap=8., age=9., side=1, tip=2., beat=0,
                event=0, vent=99., shoot=0., flow=0., wind=0., hand=1)


def paint(rgb,i,col,light):
    j = np.flatnonzero(light>.01)
    if j.size:
        idx, w = i[j], light[j].astype("f")
        for a in range(3):
            rgb[idx,a] += w*col[a]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,680),bass=Hero("bass",45,210),
                 time=0.,kick=8.,snap=8.,age=9.,vent=99.,shoot=0.,flow=0.,event=0,beat=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    b = v["bass"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(beat=e.beats,event=s.drops)
        if f.track and f.track.phrases:
            v["event"] = max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                      for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15*s.span))
    n = e.beats-v["beat"]
    turn = 1-2*(n//8%2)
    act = (s.scene+v["event"])%4
    v["time"] += dt
    t = v["time"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap or s.drop else v["snap"]+dt
    if e.snap:
        v["hand"] *= -1
    v["vent"] = 0. if s.drop or f.pad["vent"].pressed else v["vent"]+dt
    vent = v["vent"]
    burst = min(1.,max(0.,(12-vent)/3))
    go = max(s.drive,burst)
    jungle = max(burst, float(f.pad["overgrow"].held), min(1.,max(0.,(s.storm-.32)*2.4)) if s.drops else 0.)
    v["shoot"] += (jungle-v["shoot"])*(1-np.exp(-dt/(.24 if jungle else 2)))
    if s.drop:
        v["shoot"]=1.
    green = v["shoot"]
    if b.note:
        v["flow"] += .17*turn
    v["flow"] += dt*(.06+.26*b.level)*turn
    v["wind"] += dt*(.26+.38*e.air)
    v["age"] += dt
    if h.note or (h.on and abs(h.pitch-v.get("pitch",.5))>.19 and v["age"]>.29):
        v.update(age=0.,side=-v["side"],pitch=h.pitch,tip=1.125+.25*round(7*h.pitch))
    k,slap = v["kick"],v["snap"]
    strength = min(1.,.12+3*f.energy)
    air = f.knob["pressure"]
    invert = (v["event"]>=3 and green>.5) ^ (act==3 and n//16%2==1 and green>.5)
    # Rear dust is broken into fast streamers. There is no red on the near glass.
    i = v["far"]
    u = v["u"][i]
    gust = (u*.74*v["x"][i]+v["lane"][i]*1.8-v["wind"])%1
    dust = np.clip(1-gust/(.10+.12*go),0,1)*(.32+.65*v["grain"][i])
    paint(rgb,i,c["oxide"],dust*(.54+.45*e.air)*(1-.67*green))
    # A snapped seam spits glass and air down the four depth rails.
    i = v["rail"]
    z = .5-.5*v["z"][i]
    top = (v["y"][i]>0) ^ invert
    side = v["x"][i]
    valve = (side==v["hand"]) | (n//16%2==1)
    jet = np.clip(1.35-abs(z-1.15*slap)*5.7/air,0,1)*max(0.,1-slap*.8)
    paint(rgb,i,c["air"],jet*valve*(.24+.7*go))
    paint(rgb,i,c["glass"],(abs(z-.24-.45*b.level)<.08)*(.18+.49*go)*(~top))
    if vent<9:
        out = (vent*.74-z-.12*v["lane"][i])%1
        paint(rgb,i,c["air"],(out<.34*air)*top*burst*.85)
    if green>.08:
        fork = (z*2.5-v["flow"]*.54+side*.13)%1
        paint(rgb,i,c["vine"],(fork<.19)*green*(.45+.37*b.level)*(top | (act==2)))
    # Glass panels with metal ends. Panels are assembled from the ground up.
    i = v["near"]
    x = v["x"][i]
    u = 4-v["u"][i] if invert else v["u"][i]
    p = u*2
    cell = p%1
    level = min(8,2+n//3) if not s.drops else 8
    sealed = (p<level) & (cell>.16) & (cell<.58)
    push = .18*b.level*np.sin(2.7*t+x)
    seam = (cell<.077) & ((x==turn) | (u<2))
    # The load shifts to the opposite brace each eight beats.
    sealed &= (x==turn) | ((p.astype(int)+n//4)%3!=0)
    paint(rgb,i,c["glass"],sealed*(.32+.31*(x==turn)+.22*b.level)*(1-green))
    paint(rgb,i,c["air"],seam*(p<level)*(.43+.29*e.air)*(1-green))
    # Root shock expands from the seed. A snap pulls a whole strip of roof loose.
    shock = np.clip(1.4-abs(u-.12-min(k,1.1)*1.62)*3.7,0,1)*max(0.,1-k*.84)
    paint(rgb,i,c["bud"] if green>.5 else c["air"],shock*(.35+.65*go))
    shard = np.clip(1.5-abs(u-3.13-.93*slap)*3.5,0,1)*(x==v["hand"])
    paint(rgb,i,c["air"],shard*max(0.,1-slap)*(.38+.62*go))
    if green>.05:
        # One split, twins, hanging canopy. Leaf pairs alternately fold away
        # from the stem, exposing black between each blade.
        twin = v["event"]!=1 or vent>5
        reach = np.minimum(4.1,.56+vent*(1.62 if twin else 2.)-((x<0)&(not twin))*2.1)
        splay = (u if act!=2 else abs(2-u))*(1.5+.5*(act==0))
        fold = x if n//16%2 else 1
        leaf = (splay+push+v["flow"]*fold+.18*v["lane"][i])%1
        limit = (.245+.215*b.level)*f.knob["leaves"]
        open_leaf = (leaf<limit) & (u<reach) & ((x==turn) | (u<2.8) | (burst>.2))
        paint(rgb,i,c["vine"],open_leaf*green*(.69+.22*(x==turn)))
        paint(rgb,i,c["bud"],((leaf<.13)&open_leaf)*green*(.41+.52*b.pitch))
        paint(rgb,i,c["bud"],(abs(u-reach)<.26)*green)
        j = v["far"]
        frond = (v["u"][j]*1.5+v["flow"]+.21*v["x"][j])%1
        paint(rgb,j,c["vine"],(frond<.115+.11*burst)*green*(.36+.23*b.level))
    if vent<3.6:
        rip = abs((u-3.1)-np.where(x>0,-1,1)*vent*1.36)
        paint(rgb,i,c["air"],np.clip((.72*air-rip)*5,0,1)*max(0.,1-vent*.29))
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))*(1-.22*h.shine)
    # A struck bolt has a ring of black around it. Once free it buds in pairs.
    voice = max(h.level,np.exp(-v["age"]/.48))
    d = abs(u-v["tip"]-.12*green*np.sin(4*t))
    bolt = (x==v["side"]) | ((green>.62)&(n//8%2==1))
    rgb[i] *= (1-voice*.85*bolt*(d<.5))[:,None]
    paint(rgb,i,c["bud"] if green>.5 else c["air"],(d<.19+.12*h.level)*bolt*voice*s.hero_light)
    seed = u<.13+.17*b.level+.08*np.sin(1.8*t)
    rgb[i[seed]] *= .08
    paint(rgb,i,c["vine"],seed*(.7+.4*e.rumble)*s.hero_light)
    rgb *= strength
