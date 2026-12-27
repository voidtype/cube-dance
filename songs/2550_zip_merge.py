"""Roadworks. Mint headlamps queue along the bottom and a white lane
feeds the same corner from behind. Each clipped note waves one through.
One driver cuts in twice and gets the horn. On the drop the cones lift
and the zipped line races up the post and over the top. The second
junction hangs upside down. The last opens both ends of the road."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"You Know (Radio Edit)", "artist":"Zeds Dead, Oliver Heldens", "bpm":124.0, "seconds":197}
SWATCHES = {"mint":"#00ffd2", "lamp":"#e0f8ff", "cone":"#ff5712", "road":"#006cb6"}
KNOBS = {"speed":Knob(1.,.45,1.8), "bumper":Knob(1.,.56,1.42)}
PADS = {"horn":Pad("fire","cone"), "open":Pad("hold","mint")}


def junction(cube,a,flip):
    # The junction is local (1,-1,1). Distance increases in the
    # direction of traffic on every street, including through corners.
    x,y,z = a.x*(1-2*(flip%2)),a.y*(1-2*(flip//2)),a.z
    X,Y,Z = (1-x)*.5,(1+y)*.5,(1-z)*.5
    front = (cube.posts | cube.corners | (abs(z)>abs(x))) & (z>0)
    feeder = front & cube.rails & (y<0)
    ramp = cube.rails & (abs(z)<=abs(x))
    white = ramp & (x>0) & (y<0)
    lane = front & (~feeder)
    along = np.where(cube.posts | cube.corners,np.where(x>0,Y,3-Y),1+X)
    # The far lower corner belongs to the end of the queue.
    along = np.where(cube.corners & (x<0)&(y<0),3.,along)
    i,j,k,m = [np.flatnonzero(q) for q in (feeder,white,lane,ramp&~white)]
    return (i,X[i],j,Z[j],k,along[k],m,Z[m],x[m],y[m],cube.diagonals[k],cube.corners[k])


def setup(cube):
    a = Place(cube)
    return dict(hero=Hero("lead",302,1050),score=Score(),roads=[junction(cube,a,j) for j in range(4)],
                count=0, step=0., run=0., target=0., kick=9., snap=9., note=9., horn=9.,
                pitch=.5, low=0., start=0, drop=0, lane=0)


def light(rgb,i,col,power):
    j = np.flatnonzero(power>.009)
    rgb[i[j]] += col*power[j,None]


def car(d,width):
    return np.clip((width-abs(d))*75+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",302,1050),count=0,step=0.,run=0.,target=0.,kick=9.,snap=9.,
                 note=9.,horn=9.,pitch=.5,low=0.,start=0,drop=0,lane=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,run=0.,step=0.,target=0.,count=0)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    n,d = e.beats-v["start"],v["drop"]
    rush = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,rush)
    fast = max(rush,s.storm if d else 0.,float(f.pad["open"].held))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    k,r,w = v["kick"],v["snap"],v["low"]
    v["note"] += b
    v["horn"] += b
    new = h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.26)
    if new or s.drop or f.pad["horn"].pressed:
        v["count"] += 1
        hog = v["count"]%13==0 or f.pad["horn"].pressed
        if hog:
            v["horn"] = 0.
        v["target"] += 2 if hog else 1
        v["lane"] = int(v["target"])%2
        v.update(pitch=h.pitch,note=0.)
    v["step"] += (v["target"]-v["step"])*(1-np.exp(-b/.095))
    # One car length per admission. Each inlet advances on its own turn.
    speed = f.knob["speed"]
    v["run"] += b*speed*(.16+.32*w+.53*e.thump+fast*1.52)*(.18+.82*go)
    travel = v["step"]+v["run"]
    side = (s.scene+(d==2))%2
    flip = side+2*int((d==2) ^ bool(s.scene%3==2 and not rush))
    i,x,j,z,l,u,m,depth,sx,sy,diag,corner = v["roads"][flip]
    mint,lamp = (c["mint"],c["lamp"]) if not n//16%2 else (c["lamp"],c["mint"])
    size = f.knob["bumper"]
    # The head of each queue stops at a cone. Kick compresses the queue
    # from behind, brake lights running right up to the waiting car.
    beat = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    for num,idx,q,tone in ((0,i,x,mint),(1,j,z,lamp)):
        feed = (np.floor((v["step"]+num)/2)+np.clip((v["step"]+num)%2-1,0,1)+v["run"]*.5)
        pack = 3.6+.55*e.lift+.48*w
        pos = q*pack+feed+.14*e.thump*(1-q)
        gap = pos-np.rint(pos)
        body = car(gap,(.20+.06*fast)*size)
        lights = car(gap+.13*size,.06*size)
        brake = car(q-(.96-.96*min(k*1.6,1.)),.16)
        power = (.4+.16*go+.14*rush) if not num else (.3+.18*go+.12*rush)
        light(rgb,idx,tone,(.69*body+.45*lights)*power)
        light(rgb,idx,c["cone"],brake*max(0.,1.-k)*(.33+.57*go))
    # Downstream of the merge the white and turquoise cars interlock.
    # During the break the queue peters out just beyond the first bend.
    pitch = .24 if not n//8%2 else .192
    both = d>=3 and fast>.55
    road = np.where(u>1.5,3-u,u) if both else u
    phase = road/pitch-travel
    nearest = np.rint(phase)
    slot = phase-nearest
    cyan = nearest.astype(int)%2==0
    reach = 1.13+.76*go+1.15*fast+.43*h.shine
    openroad = np.clip((reach-road)*5,0,1)
    width = (.17+.056*w+.055*fast)*size
    block = car(slot,width)
    lamps = car(slot-.13*size,.065*size)
    beam = (.7*block+.34*lamps)*openroad*(.52+.13*go+.11*rush)
    light(rgb,l,mint,beam*cyan)
    light(rgb,l,lamp,beam*~cyan)
    # Slalom markers on the closed side. The clap knocks them into
    # the air one by one, the drop sends the entire set over the roof.
    cone = 2.88-u-(min(1.,r*1.95)*.39 if r<1 else 0.)-min(1.9,s.since*1.6)*rush
    cones = (cone>0)&(cone<.92)&((cone%.28)<.116)
    light(rgb,l,c["cone"],cones*(.62+.34*e.crack)*(1-.85*fast if s.since>1.35 else 1.))
    # Snare shears a chevron across the flyover, hats ping its reflectors.
    slash = abs(u-1.5)-.57*min(1.,r*1.86)
    light(rgb,l,c["road"],car(slash,.15+.07*go)*max(0.,1.15-r))
    hat = max(0.,1-abs(beat-.5)*6)*min(1.,e.air*3.6)
    light(rgb,l,c["lamp"],diag*hat*.38)
    # The drop opens the slip lanes on the side beams. Low end changes
    # the length of the skid. At the final junction the streams cross.
    q = depth if not both else np.where(sx>0,depth,1-depth)
    skid = q-(.18+.59*w)+.15*sy
    gate = (sx*sy>0) if not n//8%2 else (sx*sy<0)
    light(rgb,m,c["road"],car(skid,.085+.107*w)*np.where(gate,go,fast)*.76)
    light(rgb,m,c["mint"],car(q-min(1.,k*1.56),.13)*fast*max(0.,1-k))
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # The note gets right of way, starting with a thank-you at the merge.
    lead = v["note"]
    place = .06+min(1.,lead*1.86)*(.49+.58*v["pitch"])
    thanks = car(abs(road-place),.092+.066*h.level)
    light(rgb,l,lamp if v["lane"] else mint,thanks*max(.74*h.level,np.exp(-lead/.68))*s.hero_light)
    if v["horn"]<1.4:
        bray = abs(road-.56*v["horn"])
        light(rgb,l,c["cone"],car(bray,.245)*min(1.,1.4-v["horn"])*s.hero_light)
    # Keep the signs fixed as the cars drive through the junction.
    # The stop crosses go dark when the flyover opens.
    rgb[l[corner]] *= .12
    light(rgb,l,c["cone"],diag*(1-fast)*(.53+.22*e.crack)*s.light)
    light(rgb,l,c["mint"],(corner & ~diag)*(.07+.61*fast)*s.light)
    # Keep overlapping lamps from making a bright pulse across the road.
    np.minimum(rgb,.78,out=rgb)
    rgb *= min(1.,.2+3.4*f.energy)
