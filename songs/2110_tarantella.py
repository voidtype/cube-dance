"""A tarantella for two white heels. The little black bite moves between them
on the floor. Every sax attack stamps one foot, pushing lime venom up a leg.
Copper tambourines on the flanks rattle in answer. In the break the feet lift
clear of the spider. First drop throws the poison across the ceiling in fans,
second sends it raining down behind the dancers while both feet stamp together."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Calabria - Firebeatz Remix", "artist":"Rune RK", "bpm":128.0, "seconds":221}
SWATCHES = {"heel":"#fff4df", "lime":"#aaff00", "juice":"#33da00", "copper":"#fa3907", "bell":"#ffac22"}
KNOBS = {"stride":Knob(1,.55,1.35), "rattle":Knob(1,.2,2)}
PADS = {"stamp":Pad("fire","heel"), "venom":Pad("hold","lime")}


def setup(cube):
    x,y,z = cube.xyz.T / 1.3
    # One continuous sole per side, measured from the bottom front corner.
    # Negative under the toes, positive going up the shin.
    sole = np.flatnonzero((z>.79) & ((y<-.78) | (np.abs(x)>.79)))
    u = (1+y[sole])*.5 - (1-np.abs(x[sole]))*.5
    flank = np.flatnonzero(np.abs(x)>.8)
    rim = np.arctan2(y[flank],z[flank])*2/np.pi
    roof = np.flatnonzero(cube.rails & (y>0))
    floor = np.flatnonzero(cube.rails & (y<0))
    return dict(score=Score(), sax=Hero("lead",385,850), x=x, y=y, z=z,
                sole=sole, u=u, right=(x[sole]>0).astype(int), flank=flank, rim=rim,
                roof=roof, floor=floor, flat=np.where(abs(x)<abs(z),x,z),
                braced=cube.diagonals, joint=cube.corners, post=np.flatnonzero(cube.posts),
                hit=np.full(2,8.), height=np.array([.18,.18]), kick=9., snap=9.,
                time=0., side=0, turn=1, pitch=.5, start=0, shake=0., low=0., count=0)


def put(rgb,i,tone,a):
    j = np.flatnonzero(a>.009)
    for k in range(3):
        rgb[i[j],k] += tone[k]*a[j]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(sax=Hero("lead",385,850),kick=9.,snap=9.,start=0,time=0.,shake=0.,low=0.,count=0)
        v["hit"][:] = 8
    h = v["sax"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats,time=0.,shake=0.)
    v["time"] += b
    n,t = e.beats-v["start"], v["time"]
    swap = n//8%2
    act = (s.scene + s.drops)%4
    second = s.drops>=2
    flood = max(float(f.pad["venom"].held),min(1.,max(0.,(12-s.since)/3)))
    go = max(s.drive,flood)
    v["hit"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["turn"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    low,k,clap = v["low"],v["kick"],v["snap"]
    note = h.note or (h.on and abs(h.pitch-v["pitch"])>.14 and v["hit"].min()>.21)
    if note or f.pad["stamp"].pressed or s.drop:
        v["count"] += 1
        v["side"] ^= 1
        v["pitch"] = h.pitch
        leg = slice(None) if s.drop or (second and flood>.5) or f.pad["stamp"].pressed else v["side"]
        v["hit"][leg] = 0.
        v["height"][leg] = .12+.28*h.pitch
    x,y,z = v["x"],v["y"],v["z"]
    # Paired jingles. A clap spins the two skins in opposition, then they
    # rebound. Hats strike just the outer lip of the moving brass.
    i = v["flank"]
    v["shake"] += b*(.28+.6*go+1.5*e.lift)*f.knob["rattle"]
    sign = np.sign(x[i])
    twist = .16*np.sin(v["shake"]*np.pi)+.29*v["turn"]*np.exp(-clap/.36)
    a = (v["rim"]+twist*(sign if n//16%2 else 1))*(3 if act in (0,2) else 2)
    gap = abs(a-np.rint(a))
    front = np.where(z[i]>.65,1.,np.where(z[i]>-.6,.68,0.))
    visible = np.where((sign>0)==bool(swap),1.,.35+.65*go)
    weight = front*visible*(.32+.65*go)
    put(rgb,i,c["copper"],(gap<.086+.072*e.crack)*weight)
    put(rgb,i,c["bell"],(abs(gap-.19)<.037)*weight*(.42+e.air))
    put(rgb,i,c["bell"],(abs(v["rim"]*v["turn"]+.44-1.5*clap)<.29)*go*front)
    # Bass drives the liquid up the two front shins. On the second
    # chorus the far two carry the rivulets back to the ground.
    i = v["post"]
    up = (1+y[i])*.5
    leg = (x[i]>0).astype(int)
    head = .18+.47*low+.20*np.sin(t*1.3+leg*2.8)+.25*e.lift
    height = np.where(z[i]>0,up,1-up)
    reach = np.maximum(head,flood)
    vein = (height<reach) & ((z[i]>0) | (second & (s.storm>.55)))
    line = height*3.5-t*(.68 if act==0 else 1.13)+leg*.5
    put(rgb,i,c["juice"],vein*(np.sin(line*6.28)>-.18)*(.42+.48*low)*(.45+.55*go))
    pulse = np.abs(height-.05-v["hit"][leg]*1.28)
    put(rgb,i,c["lime"],(pulse<.14)*np.where(z[i]>0,1.,.42*second))
    put(rgb,i,c["lime"],(abs(height-reach)<.058)*vein*(.55+.42*go))
    # A kick kicks dust out along the floor. The bite is a black hole
    # with four pairs of legs scuttling along the front rail.
    i = v["floor"]
    r = abs(v["flat"][i])
    side = np.where(z[i]>.72,1.,np.where(z[i]>-.73,.69,0.))
    dust = abs(r-.86+1.57*k) if not swap else abs(r-1.54*k)
    put(rgb,i,c["copper"],(dust<.24)*go*side)
    put(rgb,i,c["bell"],(dust<.066)*go*side)
    d = abs(x[i]-.49*np.sin(t*(.76+.32*go)))
    spider = (z[i]>.75) & (d<.32)
    rgb[i[spider]] *= .08
    legs = abs(d*14+.14*np.sin(t*12)-np.rint(d*14+.14*np.sin(t*12)))<.32
    put(rgb,i,c["lime"],spider*(d>.062)*legs*(.45+.38*e.thump))
    # Fingers fling fans of droplets from the front corners. One fan
    # crosses the other the second time, then runs down the back.
    i = v["roof"]
    u = v["flat"][i]
    splash = max(flood,.75*s.storm if s.drops and s.storm>.54 else 0.)
    travel = 1-abs(u) if not second else 1+u*(1-2*swap)
    q = travel*(2.3 if not second else 1.6)-t*1.4
    fleck = abs(q-np.rint(q))
    weight = np.where(z[i]>.68,1.,.61*(z[i]>-.78))
    put(rgb,i,c["juice"],(fleck<.23)*weight*splash)
    put(rgb,i,c["lime"],(fleck<.104)*weight*splash)
    if flood:
        burst = abs(u) if not second else abs(u-.55*v['turn'])
        put(rgb,i,c['lime'],(burst<.19+.49*e.thump)*weight*flood*(z[i]>.7))
        i = np.flatnonzero(v["joint"] & (y>0) & (z>0))
        put(rgb,i,c["lime"],(v["braced"][i] | (k<.26))*flood*.91)
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))*(1-.21*h.shine)
    # Heel, dark arch, toe. Each note gets the impact first, then the
    # foot springs free of the ground by an amount set by sax pitch.
    i,u,leg = v["sole"],v["u"],v["right"]
    age = v["hit"][leg]
    hop = v["height"][leg]*np.sin(np.pi*np.minimum(1.,age/1.06))**2
    rest = (.12+.095*np.sin(t*1.3+leg*np.pi))*(1-go)
    rest += (leg!=v['side'])*(.24+.10*np.cos(t*np.pi))*go
    foot = u-(hop+rest*np.minimum(1.,age))*f.knob["stride"]
    heel = (abs(foot)<.083) | (abs(foot+.21)<.073)
    impact = np.maximum(np.exp(-age/.54),h.level*(leg==v["side"]))
    power = (.25+.16*go+.83*impact)*s.hero_light
    rgb[i[heel]] *= .11
    put(rgb,i,c["heel"],heel*power)
    rgb *= min(1.,.18+f.energy*3.5)
