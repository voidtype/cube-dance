"""An ear against a rail. A copper tremor creeps along blue steel and each
bass hit throws ballast up the sleepers. The voice makes the signal whistle
send two bright strokes up the gantry. On the drop black freight cars blot
out the frame except for slits of daylight and glowing pairs of wheels.
A return service runs backwards, then two trains pass on opposite tracks."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Sientelo", "artist": "Mefjus & Camo & Krooked", "bpm": 175.0, "seconds": 290}
SWATCHES = {"rail":"#5984a0", "copper":"#ff6906", "brake":"#ff3100",
            "gap":"#d7f6ff", "signal":"#ffca34"}
KNOBS = {"speed": Knob(1,.45,1.5), "load": Knob(1,.55,1.48)}
PADS = {"whistle": Pad("fire","signal"), "return": Pad("toggle","rail")}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    rail = np.flatnonzero((z>.76)&(y<-.78))
    sleepers = np.flatnonzero(cube.rails & (np.abs(z)<.76) & (y<0))
    car = np.flatnonzero((z>.76)&(y>=-.78))
    above = np.flatnonzero(cube.rails & (np.abs(z)<.76) & (y>0))
    through = np.flatnonzero((z<-.76) & ~cube.corners)
    return dict(hero=Hero("voice",300,900), score=Score(), rail=rail, x=x[rail],
                outside=y[rail]<-.92, sleepers=sleepers, z=z[sleepers],
                fleck=g.grain[sleepers], side=np.sign(x[sleepers]), car=car,
                u=x[car], y=y[car], upright=g.post[car], lace=cube.diagonals[car],
                above=above, roof=z[above], through=through, far=x[through]+.34*y[through],
                level=y[through], clock=0., time=0., kick=9., snap=9., rumble=0.,
                whistle=9., post=1, note=.45, start=0, count=0, travel=0., speed=0.,
                force=0., cars=0., shunt=1)


def paint(rgb,i,tone,w):
    j = np.flatnonzero(w>.004)
    ix,a = i[j],w[j].astype(np.float32)
    for ch in range(3):
        rgb[ix,ch] += tone[ch]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,900), clock=0., time=0., kick=9., snap=9.,
                 whistle=9., start=0, count=0, travel=0., rumble=0., speed=0., cars=0., force=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(travel=0.,speed=1.,cars=1.,count=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["count"] = max(1,sum(p.kind=="chorus" and (not i or ph[i-1].kind!="chorus")
                               for i,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.16))
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["whistle"] += b
    if h.note or f.pad["whistle"].pressed:
        v.update(whistle=0.,post=-v["post"],note=h.pitch)
    if e.snap:
        v["shunt"] *= -1
    v["rumble"] += (e.rumble-v["rumble"])*(1-np.exp(-b/.14))
    t,k,a,low = v["time"],v["kick"],v["snap"],v["rumble"]
    n = e.beats-v["start"]
    act, opposite, stagger = s.scene%4,n//16%2,n//8%2
    lead = max(0.,min(1.,(12-s.since)/4))
    go = max(lead,s.drive)
    v["force"] += (go-v["force"])*(1-np.exp(-b/.49))
    v["cars"] += (float(v["count"]>0 and s.storm>.46 and s.calm<4)-v["cars"])*(1-np.exp(-b/2))
    train = max(lead,v["cars"])
    way = -1 if (v["count"]==2) != f.pad["return"].active else 1
    v["speed"] += ((.29+.26*go+.24*low+.28*e.thump)-v["speed"])*(1-np.exp(-b/.28))
    v["travel"] += b*v["speed"]*f.knob["speed"]*way
    run = v["travel"]
    v["clock"] += b*(.12+.55*low+go*.13)
    clock = v["clock"]
    # Several cross ties lie under each axle. The kick fires a pressure wave
    # towards the crowd, throwing off gravel behind its leading edge.
    approach = min(1.,max(0.,(t-7)/19)) if not v["count"] else 1.
    power = approach*(.26+.74*v["force"])
    i,z = v["sleepers"],v["z"]
    step = np.cos(17*z-2*clock+v["side"]*stagger)
    thud = .78+z-2.1*k
    paint(rgb,i,c["rail"],(step>.28)*power*.73)
    paint(rgb,i,c["copper"],np.clip((.43-np.abs(thud))*7,0,1)*power)
    paint(rgb,i,c["signal"],(thud<0)*(thud>-.87)*(v["fleck"]>.75)*power*low)
    # Copper wire travelling along the audience rail. Under the train it
    # bends from the outer strip onto the inner at each pair of wheels.
    i,x = v["rail"],v["x"]
    spacing = (1.34,1.05,1.58,1.19)[act]
    car = (x-run)/spacing
    axle = np.abs(np.abs(car-np.rint(car))-.164)
    bearing = .076+.053*low+.03*lead
    hot = np.clip((bearing*f.knob["load"]-axle)*33,0,1)
    bend = v["outside"]==(hot<.38)
    paint(rgb,i,c["rail"],bend*(.58+.37*low))
    tremor = -.97+1.94*min(1.,t/18)+.065*np.sin(19*clock)
    if t>18:
        tremor = .8*np.cos(clock*.59)
    shiver = np.sin(18*x+clock*6+.7*v["outside"])
    paint(rgb,i,c["copper"],(np.abs(x-tremor)<.12+.48*low)*(shiver>-.24)*(1-train))
    paint(rgb,i,c["brake"],hot*train*1.15)
    paint(rgb,i,c["signal"],(axle<.047)*train*(.59+.39*e.thump))
    paint(rgb,i,c["copper"],np.clip((.32-np.abs(np.abs(x)-1.68*k))*9,0,1)*(.42+.57*go))
    # A moving slit of daylight between black cars. Tilt the seam so its
    # top reaches a post before its foot. The third train cuts back across it.
    i,u,y = v["car"],v["u"],v["y"]
    post = v["upright"]
    split = v["count"]>=3 and (act%2==0 or lead)
    skew = (.34+.16*low)*(-1 if opposite else 1)
    along = (u+skew*y-run)/spacing
    if split:
        along = np.where(y<0,(u+run-.33*y)/spacing,along)
    gap = np.abs(along-np.rint(along))
    light = np.clip((.105+.039*lead-gap)*42,0,1)
    door = np.abs(gap-.206)<.034
    window = (gap>.32)&(gap<.45)&((y>.78) | (np.abs(y-.26)<.18))
    if split:
        # Double deck cars with dark roofs on the last run.
        window = (gap>.3)&(np.abs(np.abs(y)-.38)<.18)
    paint(rgb,i,c["rail"],window*train*(.49+.31*low))
    paint(rgb,i,c["brake"],door*train*(.66+.34*go))
    paint(rgb,i,c["gap"],light*train*(.59+.15*lead))
    paint(rgb,i,c["copper"],v["lace"]*train*(.3+.49*low))
    if s.since<2.2:
        nose = u*way+1.04-s.since*1.51+.17*y
        paint(rgb,i,c["signal"],(np.abs(nose)<.38)*lead*.92)
    # Before the train, the rail hum runs up the pillars in standing waves.
    hum = np.sin((6+2*stagger)*y+clock+u*2.6)
    paint(rgb,i,c["rail"],(hum>.19+.16*post)*power*(1-train))
    paint(rgb,i,c["copper"],(np.abs(y+.67-1.57*k)<.26)*post*power)
    # The snare sweeps the overhead wires sideways, then spits an arc
    # down both depth beams. Track signals alternate in the distance.
    sweep = u*v["shunt"]+.82-2.1*a
    paint(rgb,i,c["signal"],(~post)*(np.abs(sweep)<.39)*power*max(0.,1.3-a))
    i,z = v["above"],v["roof"]
    paint(rgb,i,c["rail"],(np.abs(z-.66+1.5*a)<.39)*power)
    paint(rgb,i,c["copper"],(np.sin(11*z+4*run)>.38)*train*.72)
    i,w = v["through"],v["far"]
    track = (w+(run if split else -run*.66))/1.31
    paint(rgb,i,c["rail"],(np.abs(track-np.rint(track))<.137)*power*.62)
    paint(rgb,i,c["brake"],(v["level"]<-.79)*(np.cos(w*9+2*clock)>.21)*power*.65)
    build = .12+.88*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.16*h.shine)
    # A double whistle. One long yellow bar, a small white echo below.
    i,y = v["car"],v["y"]
    age = v["whistle"]
    strength = max(np.exp(-age/.72),.69*h.level)*min(1.,approach*2.5)
    if f.pad["whistle"].pressed:
        strength = 1.
    height = -.67+v["note"]*.85+.68*min(1.,age*1.48)
    signal = post & ((u*v["post"]>0) | (lead>.4))
    dist = y-height
    paint(rgb,i,c["signal"],signal*(np.abs(dist)<.17+.105*h.level)*strength*s.hero_light)
    paint(rgb,i,c["gap"],signal*(np.abs(dist+.37)<.063)*strength*s.hero_light)
    rgb *= min(1.,.21+3*f.energy)
