"""Searching. A single dodder tip tests cold steel, tracing an arch from one foot
to the next, recoiling at each refusal. A note throws its tasting hook forward.
On the drop it finds a living host, tears free of the floor and binds it in orange
coils. The next capture splits the hook in two. Bass tightens the turns, kicks
squeeze the host and each snare shows a new fork reaching into the distance."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Searching", "artist": "Kove", "bpm": 174.0, "seconds": 253}
SWATCHES = {"wire": "#ff4300", "rust": "#c82006", "steel": "#4285d9",
            "hook": "#ffceb0", "sap": "#42ff28"}
KNOBS = {"turns": Knob(1., .45, 1.65), "reach": Knob(1., .6, 1.4)}
PADS = {"catch": Pad("fire", "sap"), "fork": Pad("hold", "wire")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Unfold the arch in edge lengths. Angle about each beam identifies
    # the four separate chords, so a turn actually wraps around the steel.
    arch = np.flatnonzero((z>.95) & (cube.posts | (y>.95) | cube.corners))
    X,Y,Z = x[arch],y[arch],z[arch]
    post = np.abs(X)>Y
    u = np.where(post,np.sign(X)*(.5+(1.15-Y)/2.3), X/2.3)
    across = np.where(post,abs(X),Y)-1.15
    az = np.arctan2(Z-1.15,across)/(2*np.pi)
    steel = np.flatnonzero((cube.rails & (abs(x)>.95) & (y>0)) |
                           (cube.posts & (z<0)) | (cube.corners & (z<0) & (y>0)))
    d = np.where(cube.posts[steel],1+(1.15-y[steel])/2.3,(1.15-z[steel])/2.3)
    foot = np.flatnonzero(cube.rails & (y<0) & (z>-.8))
    return dict(hero=Hero("lead",390,1120), score=Score(), arch=arch, u=u, az=az,
                steel=steel, d=d, side=np.sign(x[steel]), foot=foot,
                root=np.where(abs(x[foot])<.96,x[foot]/2.3,np.sign(x[foot])*(1-z[foot]/2.3)),
                hunt=0.,  branch=1, reach=0., pitch=.4, kick=9., snap=9.,
                latch=99., twist=0., low=0., tries=0, split=False, note=9.)


def ink(rgb,i,col,level):
    j = np.flatnonzero(level>.01)
    rgb[i[j]] += col*level[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hunt=0.,kick=9.,snap=9.,latch=99.,tries=0,reach=0.,note=9.,
                 split=False,hero=Hero("lead",390,1120))
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["note"] += b
    v["latch"] += b
    if e.snap:
        v["branch"] *= -1
    if s.drop or f.pad["catch"].pressed:
        v["latch"] = 0.
        v["split"] = not (s.drops%2)
        if f.track and f.track.phrase:
            n = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                    for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
            v["split"] = n in (2,3,4)
    age = v["latch"]
    bind = age<10 or (age<96 and s.storm>.51 and s.calm<6)
    split = v["split"] or f.pad["fork"].held
    fan = min(1.,max(0.,(10-age)/2))
    drive = max(s.drive,fan)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    bass = v["low"]
    tick = max(0.,1-v["kick"]*1.4)
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.31):
        v.update(note=0.,pitch=h.pitch,tries=v["tries"]+1)
    taste = np.exp(-v["note"]/.42)
    v["reach"] += ((.26*taste+.14*h.level)-v["reach"])*(1-np.exp(-b/.115))
    v["twist"] += b*(.13+.42*drive+.68*bass)*(-1 if s.scene%2 else 1)
    v["hunt"] += b*(.24+.14*drive+.15*h.shine)
    t, u, az = v["hunt"],v["u"],v["az"]
    i = v["arch"]
    mirror = -1 if int(t/(2*np.pi))%2 else 1
    # While searching the thread leans over the crown, sniffs the steel
    # and retracts. On a catch the old root snaps loose in under a beat.
    if not bind:
        direction = mirror
        travel = .5-.5*np.cos(t)
        tip = min(1.31,-1.06+2.03*travel+v["reach"]*f.knob["reach"]+.17*tick)
        behind = tip-direction*u
        spiral = np.cos(6.283*(az-u*(.44+.11*bass)*f.knob["turns"]-.19*np.sin(t*4)))
        thread = (behind>0)*(spiral>.02)*(.67+.29*drive)
        ink(rgb,i,c["wire"],thread)
        ink(rgb,i,c["hook"],thread*.055*(v["tries"]%6))
        test = np.abs(u-direction*(.76+.42*np.sin(t*.77)))
        ink(rgb,i,c["steel"],(test<.21+.14*bass)*(behind<-.08)*(.54+.4*e.crack))
        j,r = v["foot"],v["root"]
        ink(rgb,j,c["rust"],(abs(r+.5*direction)<.18+.4*bass+.23*tick)*(.65+.35*tick))
        hook = np.abs(behind)
    else:
        # The green host is pulled through the crown. Successive grabs
        # cinch from the outside in, or start in the middle and fork.
        act = s.scene%3
        direction = (1 if (int(age/8)+act)%2 else -1)
        line = abs(u) if split else u*direction
        tip = (.52+.65*min(1.,age*1.8) if split else -.56+1.59*min(1.,age*1.55))
        if age>1:
            tip = .78+.22*np.cos(age*(1.58 if act==1 else .79))+.15*v["pitch"]
        line_end = 1.30-.16*tick
        body = (abs(u)<line_end) & (line<tip+.16)
        wind = (line*(2.35+.72*bass+.39*act)*f.knob["turns"]+v["twist"]+az)
        wrap = np.cos(6.283*wind)
        live = abs(line-(.82-.36*tick))<.31+.16*fan
        ink(rgb,i,c["sap"],live*(abs(u)<1.31)*(wrap<-.22)*(.71+.23*fan))
        ink(rgb,i,c["wire"],body*(wrap>-.07-.18*fan)*(1.+.3*fan))
        ink(rgb,i,c["hook"],body*(wrap>.82)*(.26+.46*tick))
        hook = abs(line-tip+(.22-v["reach"])*f.knob["reach"])
        # Compression on the kick displaces the green knot onto the other post.
        ink(rgb,i,c["sap"],(abs(line+.8)<.38)*tick*(wrap<0))
    if v["snap"] < .86:
        # A sharp tug runs from the struck shoulder down the front.
        recoil = abs(u*v["branch"]-.43-.95*v["snap"])
        ink(rgb,i,c["wire"] if bind else c["steel"],(recoil<.21)*drive*(1-v["snap"]))
    # Snare forks spring from the top joints. The opposite steel rod
    # carries a moving set of blue notches under the bass.
    j,d,side = v["steel"],v["d"],v["side"]
    gap = d-1.52*v["snap"]
    fork = (abs(gap)<.25)*max(0.,1-v["snap"]*.76)*((side==v["branch"]) | split)
    comb = np.cos(6.283*(d*(1.7+.44*(s.scene%2))-.25*v["twist"]+.15*side))
    bar = (comb>.75-.32*bass)*((side!=v["branch"]) | (fan>.1) | (d<.38))
    ink(rgb,j,c["sap"] if bind else c["steel"],bar*(.32+.43*bass+.21*fan))
    ink(rgb,j,c["wire"] if bind else c["hook"],fork*(.38+.60*drive))
    ink(rgb,j,c["steel"],(abs(d-.13-1.6*v["kick"])<.29)*tick*drive)
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(.84+.18*fan)
    # A bright terminal hook, with a hot collar and a black notch behind it.
    head = np.clip((.16+.09*taste-hook)*28,0,1)
    rgb[i] *= (1-.83*(hook<.24+.09*taste))[:,None]
    ink(rgb,i,c["wire"],head*s.hero_light)
    ink(rgb,i,c["hook"],head*(.38+.69*taste+.31*h.level)*s.hero_light)
    if bind:
        rgb[i[abs(u)>1.31]] = 0.
    rgb *= min(1.,.2+3.6*f.energy)
