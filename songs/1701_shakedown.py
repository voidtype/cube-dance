"""Two hands pat the front posts down. Each growl slaps another pocket flat,
leaving black above the steel palms. Boot heels kick out below. In the break
a glint of brass gives the game away. The drop stands the whole search on its
head. Snare hits shake coins out of the upturned boots, bouncing off the floor.
Second time the loot flies across the front too, as gravity turns sideways."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Shakedown - Original Mix", "artist": "DC Breaks", "bpm": 174.0, "seconds": 258}
SWATCHES = {"steel":"#dcf5ff", "denim":"#174bce", "seam":"#398aff",
            "brass":"#ff9005", "gold":"#ffdf53"}
KNOBS = {"palm":Knob(1,.55,1.6), "bounce":Knob(1,.25,1.75)}
PADS = {"loot":Pad("fire","gold"), "invert":Pad("toggle","seam")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # The two axes exchange roles when the second search rolls on its side.
    views = []
    for across, up in ((x,y),(y,-x)):
        upright = np.abs(up) < np.minimum(abs(across),abs(z))
        face = z > .74
        long = abs(z) < np.minimum(abs(across),abs(up))
        leg = np.flatnonzero(upright)
        rail = np.flatnonzero(~upright)
        views.append((leg, up[leg], np.sign(across[leg]), face[leg],
                      rail, np.sign(up[rail]), np.where(long,z,across)[rail],
                      long[rail], face[rail], np.sign(across[rail])))
    return dict(views=views, score=Score(), growl=Hero("bass",70,265),
                section=0, count=0, start=0, slap=9., kick=9., snap=9., bags=[], time=0.,
                palm=np.array([.79,.79]), aim=np.array([.79,.79]))


def paint(rgb, idx, colour, amount):
    j = np.flatnonzero(amount>.012)
    rgb[idx[j]] += amount[j,None]*colour


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(count=0,start=0,slap=9.,kick=9.,snap=9.,bags=[],growl=Hero("bass",70,265))
        v["palm"][:] = v["aim"][:] = .79
    h = v["growl"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    if s.drop:
        v.update(start=e.beats,count=0,bags=[],section=s.drops)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["section"] = max(s.drops,sum(
                p.kind=="chorus" and (i==0 or phrases[i-1].kind!="chorus")
                for i,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)))
    n = e.beats-v["start"]
    blast = np.clip((10-s.since)*.5,0,1)
    go = max(s.drive,blast)
    upended = (s.drops>0 and (s.storm>.52 or (s.drive>.52 and s.calm<2)))
    sideways = upended and v["section"]%2==0 and n//16%2==0
    flip = -1 if upended ^ f.pad["invert"].active else 1
    leg,y,side,near,rail,end,u,depth,front,hand = v["views"][int(sideways)]
    y = y*flip
    v["kick"] = 0 if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0 if e.snap or s.drop else v["snap"]+b
    v["slap"] += b
    # A search runs eight hand spans. Release a pocket only on a real impact.
    if h.note or s.drop or ((e.snap or e.kick) and v["slap"]>.39):
        i = 0 if s.drop else v["count"]%8
        right = (7-i if n//8%2 else i) if upended else (i+2*(n//16%2))%8
        if s.scene%3 == 2:
            i,right = (0,4,1,5,2,6,3,7)[i],7-right
        v["aim"][:] = .77-.22*np.array([i,right])
        v["count"] += 1
        v["slap"] = 0.
    v["palm"] += (v["aim"]-v["palm"])*(1-np.exp(-b/.063))
    slap = np.exp(-v["slap"]/.32)
    # Behind each hand a row of heavy pockets. Their flaps compress with the sub.
    bob = (.11*np.sin(14*v["snap"])*np.exp(-v["snap"]/.63) if upended
           else .09*np.sin(v["time"]*.83)*(1-go))
    palm = np.where(side>0,v["palm"][1],v["palm"][0])+bob
    gap = palm-y
    bass = .6*e.rumble+.4*h.level
    w = (.115+.056*slap+.038*h.level)*f.knob["palm"]
    depth_gain = np.where(near,1.,(side==(-1 if n//8%2 else 1))*.38*go)
    fabric = (gap>w+.045)&(gap<.59+1.18*bass)
    stitch = (gap*2.5-.28*bass)%1
    paint(rgb,leg,c["denim"],fabric*(stitch<.48+.34*bass)*depth_gain*(.41+.55*bass))
    paint(rgb,leg,c["seam"],fabric*(stitch<.11)*depth_gain*.65)
    # Boot soles, toe caps and heels. Kicks split them out from the middle.
    boot = end*flip<0
    k = min(1.,v["kick"]*1.85)
    toe = np.where(depth,(1-u)*.5,abs(u))
    d = toe-(k if n//8%2==0 else 1-k)
    weight = np.where(front,1.,np.where(depth & (u>-.15),.6,0.))*(.48+.52*go)
    sole = (toe>.73-.35*bass) & boot
    paint(rgb,rail,c["denim"],sole*weight*(.74+.21*bass))
    paint(rgb,rail,c["seam"],boot*(abs(d)<.225)*weight*max(0,1-v["kick"]**2))
    paint(rgb,rail,c["steel"],boot*(abs(d)<.085)*weight*e.thump)
    # The snare finds a telltale glint in the heels. Once inverted it breaks them open.
    r = v["snap"]
    jaw = abs(toe-.89+.71*min(1.,r*1.45))
    paint(rgb,rail,c["brass"],boot*(jaw<.26)*weight*max(0,1-r)*1.3)
    if upended:
        paint(rgb,rail,c["brass"],(~boot)*(toe<.16+.37*bass)*weight*(.5+.4*e.rumble))
        paint(rgb,rail,c["gold"],boot*(toe>.78)*blast*weight*.82)
    if s.drop or (upended and e.snap) or f.pad["loot"].pressed:
        v["bags"] = v["bags"][-1:]+[[0.,1 if n%4<2 else -1]]
    for bag in v["bags"]:
        bag[0] += b
        # Unequal falls, then two decreasing rebounds, then roll along the sill.
        t = bag[0]
        age = t*np.where(side==bag[1],1.,.79)
        lift = np.maximum(0,1-age**2)
        for start,span,high in ((1.,.79,.43),(1.79,.49,.155)):
            q = (age-start)/span
            lift += np.maximum(0,4*q*(1-q))*high*f.knob["bounce"]
        delta = y-(.88-1.76*lift)
        shine = np.clip((2.4-age)*2,0,1)*depth_gain
        paint(rgb,leg,c["brass"],(abs(delta)<.145)*shine)
        paint(rgb,leg,c["gold"],(abs(delta)<.077)*shine)
        roll = (t*np.where(hand==bag[1],1.,.79)-1)*.68
        chip = (~boot)&(abs(toe-1+roll)<.125)&(roll>0)
        paint(rgb,rail,c["gold"],chip*weight)
    v["bags"] = [bag for bag in v["bags"] if bag[0]<3.2]
    rgb *= s.light*(.23+.77*min(1,max(0,s.togo/8)))*(1-.17*slap)
    # A blue cuff separated from each white palm by a black notch.
    cuff = (gap>w+.045)&(gap<w+.19)
    paint(rgb,leg,c["seam"],cuff*s.hero_light*depth_gain*.9)
    hit = np.abs(gap)<w
    rgb[leg[hit]] = c["steel"]*(depth_gain[hit,None]*s.hero_light*(.52+.45*slap+.22*h.level))
    rgb *= min(1.,.15+3*f.energy)*(.78+.16*blast)
    # Cap overlapping coins and boots without losing the white palm silhouette.
    np.minimum(rgb,.79,out=rgb)
