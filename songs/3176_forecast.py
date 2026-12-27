"""A coarse coastal forecast resolves into a cyclone. With every phrase
the patches split again. A high note picks out the eye, kicks push pressure
rings inland and the snare blows rain off the leading edge. At landfall the
grid vanishes into a continuous silver hook over a dark emerald shore.
The second front curls the other way and a second eye breaks away."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Resolution", "artist":"Technimatic", "bpm":160.0, "seconds":297}
SWATCHES = {"shore":"#06815a", "sound":"#00b9ac", "sand":"#ce9954",
            "rain":"#47efd0", "silver":"#d9ffff"}
KNOBS = {"wind":Knob(1,.25,1.85), "detail":Knob(0,-2,2)}
PADS = {"split":Pad("hold","rain"), "squall":Pad("fire","silver")}


def setup(cube):
    keep = np.flatnonzero(cube.xyz[:,2]>-.91)
    x,y,z = (cube.xyz[keep]/1.3).T
    # Distance round the crowd's square, measured in half edges. The
    # four depth rails continue the storm backwards as it curls away.
    r = np.maximum(np.abs(x),np.abs(y))
    a, b = x/r, y/r
    u = np.where(b>=np.abs(a),a,np.where(a>=np.abs(b),2-b,np.where(b<=-np.abs(a),4-a,6+b)))
    depth = np.clip(1-z,0,2)
    side = cube.rails[keep] & (np.abs(z)<np.abs(x))
    near = (z>.74) & (~side)
    reach = np.where(near,1.,np.where(side,.43-.235*depth,.08)).astype(np.float32)
    grid = []
    for size in (1,2,4,8,16,32,64):
        # A square patch has one reading until we get better information.
        pitch = 2./size
        q = (np.floor((u+1)/pitch)+.5)*pitch-1
        back = np.floor(depth/pitch)*pitch
        grid.append((q,back, np.sin(q*2.36+1.9*back), np.cos(q*5.5-2.2*back)))
    return dict(score=Score(), hero=Hero("lead",450,1100), grid=grid,
                u=u, depth=depth, reach=reach, near=near, keep=keep, y=y, x=x, sky=np.zeros((len(keep),3),np.float32),
                wind=0., roll=0., clock=0., kick=9., snap=9., mark=9., pitch=.5, push=0.,
                front=0., bass=0., start=0, drop=0, gust=1., origin=0., dry=0., hot=0.)


def paint(rgb, w, col):
    for k in range(3):
        rgb[:,k] += w*col[k]


def arc(d):
    return d-8*np.rint(d*.125)


def render(f,out):
    rgb = np.zeros((f.state["keep"].size,3),np.float32)
    v,c = f.state,f.colour
    if f.discontinuity:
        v["sky"].fill(0)
        v.update(hero=Hero("lead",450,1100), wind=0., roll=0., clock=0., kick=9., snap=9., mark=9.,
                 pitch=.5, push=0., front=0., bass=0., start=0, drop=0, gust=1., origin=0., dry=0., hot=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, wind=0., roll=0., push=0., front=1., drop=s.drops)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["drop"] = sum(q.kind=="chorus" and (i==0 or ph[i-1].kind!="chorus")
                            for i,q in enumerate(ph) if q.time<=(f.track.elapsed or 0))
    n = e.beats-v["start"]
    act = (s.scene+max(0,v["drop"]-1))%4
    land = max(0.,min(1.,(12-s.since)/4))
    go = max(land,s.drive)
    t = v["clock"] = v["clock"]+b
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.16))
    bass = v["bass"]
    v["mark"] += b
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.21 and v["mark"]>.32):
        v.update(mark=0., pitch=h.pitch)
        v["push"] += .14+.36*h.pitch
    if e.snap or f.pad["squall"].pressed:
        v.update(snap=0.,gust=-v["gust"])
    else:
        v["snap"] += b
    v["hot"] = 1. if f.pad["squall"].pressed else v["hot"]*np.exp(-b/1.25)
    goal = max(land,float(s.storm>.64 and s.calm<4 and s.drops>0))
    v["front"] += (goal-v["front"])*(1-np.exp(-b/2))
    live = v["front"]
    v["dry"] = 0. if live>.5 else v["dry"]+b
    # Each note shoves the eye forward. Every other sixteen the hook
    # stalls over the headland, folds up and then sweeps round it.
    lurch = v["push"]*(1-np.exp(-b/.135))
    v["push"] -= lurch
    way = -1 if v["drop"]==2 else 1
    pace = (.085+.18*go+.26*live)*f.knob["wind"]
    v["wind"] += b*pace+lurch
    v["roll"] += b*(.13+.21*go)*f.knob["wind"]
    eye = v["wind"]
    if n//16%2:
        eye = eye+.77*np.sin(eye*1.57)
    eye = way*eye
    if e.kick or s.drop:
        v.update(kick=0.,origin=eye)
    else:
        v["kick"] += b
    k, snap = v["kick"], v["snap"]
    raw, depth, reach = v["u"],v["depth"],v["reach"]
    # Land and sea. Smaller forecast cells resolve the coves that
    # the previous scale missed. The tide reaches further on deep bass.
    detail = max(min(5,int(v["dry"]//16)), int(5*e.lift), int(live*6.5))
    level = max(0,min(6,detail+round(f.knob["detail"])))
    q,z,coast,cove = v["grid"][level]
    flow = v["roll"]
    tide = np.cos(q*1.57-z*1.4-flow)+.47*coast+.23*cove
    beach = np.abs(tide-.34+.51*bass)
    mask = (tide>.40-.51*bass)&(tide<.78-.18*bass)
    wet = .42+.38*go+.15*bass
    paint(rgb, mask*reach*wet, c["shore"])
    paint(rgb, (beach<.058+.081*bass)*reach*(.51+.30*go),c["sand"]*(1-live)+c["sound"]*live)
    # Pressure wave travels both ways from the position of the last kick.
    if k<1.32:
        radius = np.abs(arc(raw-v["origin"]))+.72*depth
        wave = np.clip((.28+.12*bass-np.abs(radius-.24-3.48*k))*6,0,1)
        paint(rgb, wave*reach*(.23+.51*go)*min(1.,(1.32-k)*3),c["sound"])
    # Sheets of slanted rain. They peel off one flank on each snare.
    if snap<1.38:
        slant = v["y"]+.57*v["gust"]*v["x"]+.38*depth
        shower = np.abs(slant-1.38+2.52*snap)
        drops = np.cos(raw*20+depth*17+snap*5) > -.38
        paint(rgb,(shower<.26)*drops*reach*max(.21+.45*go,v["hot"]),c["rain"])
    # Soften the coarse jumps between readings but keep the silver
    # edge of the cyclone separate, so each pitched attack stays sharp.
    np.minimum(rgb,.68,out=rgb)
    v["sky"] += (rgb-v["sky"])*(1-np.exp(-b/.115))
    rgb[:] = v["sky"]
    rgb *= s.light*(.20+.80*max(0.,min(1.,s.togo/8)))

    # An unresolved prediction is a group of squares. The true storm
    # has a black eye, a sharp silver lip, and long, bent rain bands.
    tone = max(h.level*.72,np.exp(-v["mark"]/.43))
    twin = f.pad["split"].held or live>.5 and (v["drop"]==2 or act==2 or n//8%2)
    length = .65+.24*go+.73*live+.28*bass
    for other in range(1+int(twin)):
        head = (4-eye if act%2 else eye+4) if other else eye
        sign = -way if other and act%2 else way
        bend = (.72+.48*np.sin(flow))*depth-.92*depth*depth
        trail = arc(sign*(head-raw)+bend)
        rough = arc(sign*(head-q)+z*.36)
        fog = np.clip((.95+.05*go-np.abs(rough-.26))*2.3,0,1)
        body = np.clip((length-trail)/length,0,1)*(trail>.10)
        curl = np.abs(trail+.30)
        edge = np.clip((.113+.12*live+.106*tone-curl)*10,0,1)
        hook = np.maximum(body,edge)
        strength = s.hero_light*reach*(.41+.59*min(1.,s.togo/5))*(.55+.45*live)
        if other:
            strength *= .61
        shade = np.maximum(hook*live,fog*(1-live))
        clear = np.clip((.30-np.abs(trail+.005))*6,0,1)*live
        rgb *= (1-np.maximum(.87*shade,clear)*reach)[:,None]
        paint(rgb, strength*shade*(.68+.24*go),c["sound"] if not other else c["rain"])
        if live>.02:
            streak = np.clip(1.1-np.abs(trail-.53-.22*np.sin(flow))*4,0,1)
            paint(rgb, strength*live*(streak+.26*body),c["silver"])
        # The eye stays on the near frame, even in the coarsest forecast.
        point = v["near"]*edge*(.45+.55*tone)
        paint(rgb,point*strength,c["silver"])
    np.minimum(rgb,.75+.16*land,out=rgb)
    out[v["keep"]] = rgb*min(1.,.24+f.energy*3.5)
