"""Two brass spools rock a length of oxide tape. High notes leave yellow chinagraph
marks. A slanting blade snips off lengths which curl into a heap below. On the first
drop the scraps run back through the head at speed, on the next the feed reverses,
and the last edit runs two prints with their splices staggered."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Radio Edit", "artist": "DJ Delicious/Till West", "bpm": 125.59, "seconds": 155}
SWATCHES = {"oxide": "#ae4e20", "label": "#cbfff3", "wax": "#ffed05",
            "brass": "#de8b30", "blade": "#62ffc2", "leader": "#fffde6"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # Tape length runs across the head and bends down at either end.
    upper = np.flatnonzero((z>.78)&(y>.67))
    guide = x[upper]+np.sign(x[upper])*(1-y[upper])
    reels = []
    for i in (3,7,2,6):
        dr = (cube.xyz-cube.corner_xyz[i])/1.3
        r = np.linalg.norm(dr,axis=1)
        ix = np.flatnonzero(r<.78)
        axis = np.abs(dr[ix]).argmax(axis=1)
        # Each of the three spokes has a different angle about the axle.
        theta = axis/3 + .76*r[ix] + dr[ix,0]*.25 - dr[ix,2]*.32
        reels.append((ix,r[ix],theta.astype(np.float32),cube.diagonals[ix]))
    sides = np.flatnonzero(g.post)
    low = np.flatnonzero(y<-.78)
    return dict(score=Score(), pen=Hero("lead",660,1490), reels=reels, upper=upper,
                guide=guide, low=low, coil=np.arctan2(x[low],z[low])*4/np.pi,
                sides=sides, down=1-g.up[sides], bevel=.63*(np.abs(x[sides])-np.abs(z[sides])),
                right=x[sides]>0, front=z[sides]>0, scraps=[], tick=0., transport=0.,
                mark=0., cuts=0, blade=9., kick=9., heap=0., reel=0.)


def ink(rgb, ix, tone, amount):
    for k in range(3):
        rgb[ix,k] += amount*tone[k]


def render(f,rgb):
    p,c = f.state,f.colour
    h = p["pen"]
    s = p["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if f.discontinuity:
        p.update(scraps=[],tick=0.,transport=0.,mark=0.,cuts=0,blade=9.,kick=9.,heap=0.,reel=0.)
    if s.drop:
        p.update(tick=0.,heap=1.,transport=0.,scraps=[])
    p["tick"] += dt
    t = p["tick"]
    splice = max(0.,1-s.since/12.)
    drive = max(s.drive,splice)
    loud = min(1.,3.4*f.energy)
    group = e.beats//8
    double = s.drops>=3 or s.scene%3==2
    rewind = (s.drops==2) ^ (group%4==3)
    way = -1 if rewind else 1
    rock = t%8>6 and splice==0
    speed = (.11+.32*drive+1.22*splice)*(1+.45*e.thump)
    if rock:
        speed = .58*np.cos(np.pi*(t%8-6))
    p["transport"] += way*speed*dt
    p["reel"] += way*(speed+.14*e.rumble)*dt
    p["kick"] = 0. if e.kick or s.drop else p["kick"]+dt
    p["blade"] += dt
    if h.note:
        p["mark"] = 1.35*(h.pitch-.5)
    if e.snap or s.drop:
        p["cuts"] += 1
        p["blade"] = 0.
        side = (p["cuts"]%2==0) ^ rewind
        p["scraps"] = p["scraps"][-3:]+[[0.,side,.24+.16*e.voice]]
        p["heap"] = min(1.,p["heap"]+.12)
    p["heap"] = max(0.,p["heap"]-dt*(.095 if splice else .024))
    # Ratchets bite on the kick. A hub on the diagonal lacing remains
    # visible as the spokes travel from the header to the side rails.
    punch = max(0.,1.-p["kick"]/.76)
    for j,(ix,r,theta,cross) in enumerate(p["reels"]):
        if j>=2 and splice<.28:
            continue
        angle = theta + (-1 if j%2 else 1)*p["reel"] + j*.27
        full = (j%2==group%2)
        size = (.34+.17*full+.16*drive+.09*splice)
        spoke = (angle%1.) < (.35+.19*punch)
        strength = 1. if j<2 else .54*drive
        ink(rgb,ix,c["brass"],(r<size)*spoke*(.54+.36*punch)*strength)
        ink(rgb,ix,c["label"],cross*strength*(.23+.36*e.air))
        ring = np.abs(r-.16-.5*(1-punch))
        ink(rgb,ix,c["wax"],(ring<.21)*punch*strength)
    # Cuttings fall in loops, with the back side of the loop trailing the front.
    ids,y = p["sides"],p["down"]
    front,right = p["front"],p["right"]
    for cut in p["scraps"]:
        cut[0] += dt
        age,side,width = cut
        pos = .84*age-.19*(right!=side)-.14*(~front)
        d = pos-y-p["bevel"]
        level = np.where(front,1.,.46*splice)*(.28+.72*drive)
        strip = (d>0)&(d<width)&((right==side)|double|(splice>.1))
        ink(rgb,ids,c["oxide"],strip*level)
        ink(rgb,ids,c["blade"],(np.abs(d)<.069)*level*(1.05-.28*age))
    p["scraps"] = [cut for cut in p["scraps"] if cut[0]<2.15]
    # Bass piles loose loops up the legs. Their bright splices disappear
    # back up the machine when the editor runs the uncut print.
    pile = .04+.18*p["heap"]+.31*e.rumble
    folded = y+.055*np.sin(3*t+right*2)+.5*p["bevel"]
    curl = (folded+.12*p["transport"])%.24
    ink(rgb,ids,c["brass"],(folded>1-pile)*(curl<.112)*(.22+.58*drive)*np.where(front,1.,.52*splice))
    if splice>0 or (double and drive>.5):
        tabs = ((y+p["transport"]*.48+right*.19)%.4)<.122
        ink(rgb,ids,c["leader"],tabs*(.36+.53*splice)*np.where(front,1.,.62))
    base,q = p["low"],p["coil"]
    folded = q+.23*np.sin(4*q+2*t)
    wound = np.abs(q)<(.52+1.05*p["heap"]+.8*e.rumble)
    loop = (folded-.39*p["transport"])%.87
    ink(rgb,base,c["oxide"],wound*(loop<.43)*(.56+.59*e.rumble))
    ink(rgb,base,c["label"],wound*(loop<.13)*(.35+.47*e.air))
    # Expose a longer stroke on alternating pairs of bars.
    head,x = p["upper"],p["guide"]
    phase = (x-p["transport"])%(.52 if double or splice else .94)
    ink(rgb,head,c["oxide"],(phase>.29)*(.6+.27*drive))
    ink(rgb,head,c["leader"],(phase<.125)*(.52+.56*splice))
    blade = p["blade"]
    if blade<.5:
        edge = x-p["mark"]-way*(blade*2-.44)
        ink(rgb,head,c["blade"],(np.abs(edge)<.22)*(1.-blade))
    rgb *= loud*s.light*min(1.,.23+.085*max(0.,s.togo))*(1+.36*splice)
    # Wax pencil jumps to the pitch, dwells while held, then travels on the tape.
    age = h.since/s.span
    point = p["mark"]+way*min(.5,age*.27)*(not h.on)
    wax = max(.18,h.level,1.-age*1.55)
    nib = np.abs(x-point)
    rgb[head[nib<.34]] *= 1-.94*wax
    ink(rgb,head,c["wax"],(nib<.21)*wax*1.45*loud*s.hero_light)
    ink(rgb,head,c["leader"],(nib<.09)*wax*loud*s.hero_light)
