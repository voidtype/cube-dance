"""Sweet Melody is a wooden marble tree. A cream bead bounces down six
apricot and sage leaves, knocking them down in turn. Bass swings the long
leaves out and the kick rolls the beads to the roots. The clap flicks
them back up into the crown. Four trees spill in a round at the drop,
then play upside down, in contrary pairs and finally in a double cascade."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Place, Score, Hero

API = 1
SONG = {"title": "Sweet Melody", "artist": "Stephane Deschezeaux", "bpm": 118.0, "seconds": 340}
SWATCHES = {"wood": "#ad3f13", "apricot": "#ff7725", "sage": "#61b083",
            "bead": "#fff1cb", "honey": "#ffbe54"}
KNOBS = {"bounce": Knob(1., .2, 1.65), "spread": Knob(1., .58, 1.34)}
PADS = {"spill": Pad("fire", "bead"), "uphill": Pad("toggle", "sage")}


def setup(cube):
    a = Place(cube)
    i = np.flatnonzero(cube.posts)
    # Order from the left tree in front, clockwise. Each of the three
    # vertical rods carries the tip of a different leaf in the spiral.
    tree = np.array([1,0,3,2])[a.quarter]
    lane = np.where(np.abs(a.x[i])<.88, 0, np.where(np.abs(a.z[i])<.88, 2, 1))
    y = np.clip((.77-a.y[i])/.2567, .001, 5.999)
    r = np.flatnonzero(cube.rails)
    w = np.where(np.abs(a.x[r])<np.abs(a.z[r]), a.x[r], a.z[r])
    j = np.flatnonzero(a.corner)
    return dict(score=Score(), hero=Hero("lead",340,1190),
                posts=i, tree=tree[i], lane=lane, y=y, row=y.astype(int),
                rail=r, along=w, top=a.y[r]>0, near=a.z[r]>.7, branch=tree[r], high=a.y[r]>.9, side=np.abs(a.z[r])<.74,
                joint=j, which=tree[j], crown=a.y[j]>0, lace=cube.diagonals[j],
                shell=np.abs(a.z[j])>.94, radius=a.arm[j],
                ring=np.zeros((4,6),np.float32), delay=[], last=np.zeros(4,int),
                age=np.full(4,9.), t=0., roll=99., kick=9., clap=9., note=9.,
                step=-1, start=0, part=0, pitch=.5, low=0.)


def lay(rgb, ids, tone, value):
    lit = np.flatnonzero(value>.008)
    use = ids[lit]
    light = value[lit].astype(np.float32)
    for j in range(3):
        rgb[use,j] += tone[j]*light


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(roll=99., kick=9., clap=9., note=9., step=-1, start=0, part=0,
                 delay=[], hero=Hero("lead",340,1190))
        v["age"][:] = 9.
        v["ring"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    v["roll"] += b
    v["note"] += b
    if s.drop:
        v.update(start=e.beats, part=s.drops-1, step=-1, delay=[])
        if f.track and f.track.phrase:
            v["part"] = max(0,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                   for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.16)-1)
    if s.drop or f.pad["spill"].pressed:
        v["roll"] = 0.
    t, roll, part = v["t"], v["roll"], v["part"]%4
    n = e.beats-v["start"]
    spill = min(1., max(0., (10-roll)/2))
    drive = max(spill,s.drive)
    chorus = bool(spill or (s.drops and s.storm>.63 and drive>.4))
    mode = (part+s.scene)%4 if chorus else 0
    flip = (n//8)%2
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap or s.drop else v["clap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    k, clap, bass = v["kick"], v["clap"], v["low"]
    # Each attack moves the front marble. Its echo falls on the next
    # tree after a fraction of a beat. The actual notes set the spacing.
    heights = v["ring"]
    heights *= np.exp(-b/.72)
    v["age"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.29):
        v.update(note=0., pitch=h.pitch, step=(v["step"]+1)%6)
        first = (n//16+part)%2
        for q in range(4 if chorus else 2):
            if q==1 and not chorus and s.opened<8 and not s.drops:
                break
            who = (first,1-first,2+first,3-first)[q]
            v["delay"].append([q*(.14 if flip else .24),who,v["step"],1.-q*.14])
    # The fistful: a ripple of impacts, then a gap, then another handful.
    if roll<8:
        for q in range(4):
            off = roll-q*(.14 if part!=2 else .05)
            if off<0:
                continue
            key = int(off*4)
            if (off-b)*4 < key and key%8<6:
                v["delay"].append([0.,q,key%8,1.])
    turn = np.array([False,False,False,False])
    if mode==1:
        turn[:] = True
    elif mode==2:
        turn[[1,3]] = True
    elif mode==3:
        turn[:] = bool(flip)
    if f.pad["uphill"].active:
        turn = ~turn
    waiting = []
    for item in v["delay"]:
        item[0] -= b
        wait,q,row,hit = item
        if wait>0:
            waiting.append(item)
        else:
            leaf = 5-row if turn[q] else row
            heights[q,leaf] = hit
            v["last"][q], v["age"][q] = leaf, 0.
            if mode==3:
                heights[q,5-leaf] = .83
    v["delay"] = waiting
    i, q, row, y = v["posts"], v["tree"], v["row"], v["y"]
    strength = heights[q,row]
    # Each leaf flexes below the strike, then kicks back against the bead.
    dip = .23*strength*np.sin(6*v["age"][q])*f.knob["bounce"]
    leaf = y-row-.48-dip-.105*(v["lane"]-1)*np.where(q%2,1.,-1.)
    phase = (row+q+(n//16))%3
    tip = phase==v["lane"]
    reach = (.12+.018*row+.045*bass)*f.knob["spread"]
    visible = np.array([1., 1. if s.opened>=8 or s.drops else .38, .16+.45*drive, .16+.45*drive])
    if chorus:
        visible[:] = [1.,1.,.74,.74]
    body = (np.abs(leaf)<reach)*visible[q]*(.39+.29*drive+.21*strength+.16*spill)
    body *= np.where(tip,1.35,.78)
    body *= np.where((q>=2) & ~tip,.055,1.)
    body *= np.where((q<2) & ~tip & (v["lane"]==2) & (strength<.25),.06,1.)
    green = (row+q+mode)%2==0
    lay(rgb,i,c["apricot"],body*~green)
    lay(rgb,i,c["sage"],body*green)
    # On a clap the light springing off a leaf is caught at the crown.
    fly = np.abs(y-(5.9-8.9*clap))
    lay(rgb,i,c["honey"],(fly<.47)*visible[q]*(.4+.41*drive)*((q<2) | tip))
    # Low notes pull the roots out from the corners. The kick scatters a
    # pair of seeds across the intervening black space and back again.
    i, top, x, branch = v["rail"], v["top"], v["along"], v["branch"]
    r = np.abs(x)
    front = v["near"]
    # Leave the far edge black. Side branches answer one at a time.
    reg = np.where(front,1.,.65*v["side"]*((branch%2==flip) | (spill>.4)))
    reg *= (~top | v["high"] | front)
    root = (r>.73-.36*bass)*~top*reg
    lay(rgb,i,c["wood"],root*(.67+.57*drive))
    rollin = abs(.72-1.83*k)
    balls = np.abs(r-rollin)
    lay(rgb,i,c["apricot"],~top*(balls<.135)*reg*(.43+.57*drive))
    lay(rgb,i,c["bead"],~top*(balls<.059)*reg*(.52+.38*drive))
    # An offbeat tick rocks the high tray. The clap throws the lid wide.
    tilt = .26*np.sin(t*np.pi*.5)+.14*flip
    bank = np.abs(x-tilt)
    tray = np.abs(bank-.27-.29*e.crack)<.105+.045*spill
    lay(rgb,i,c["sage"],top*tray*reg*(.52+.38*drive))
    lay(rgb,i,c["honey"],top*(np.abs(r-.94*clap)<.125)*reg*(.52+.45*drive))
    teeth = (np.cos(30*x+flip*np.pi)>.42) & top & ~tray
    lay(rgb,i,c["bead"],teeth*reg*e.air*max(0.,1-5*abs(f.audio.beat-.5)))
    # Carved seed cups below, forked branches above. The bottom leaf
    # rings the matching cup, the top leaf wakes the crossed lacing.
    i, q, crown = v["joint"], v["which"], v["crown"]
    mouth = heights[q,np.where(crown,0,5)]
    cross, face = v["lace"], v["shell"]
    active = (q<2) & ((q==flip) ^ crown | (spill>.1))
    edge = np.where(crown,e.crack,e.thump)
    lay(rgb,i,c["wood"],face*~cross*active*(.43+.46*bass+.27*spill))
    lay(rgb,i,c["sage"],cross*crown*active*(.34+.56*edge+.17*spill))
    lay(rgb,i,c["apricot"],cross*~crown*active*(.28+.6*edge+.28*spill))
    lay(rgb,i,c["honey"],(v["radius"]<.195)*face*(mouth+.48*spill)*visible[q])
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/9)))*(1-.18*h.shine)
    # The marble springs off the wood, hangs at the apex and drops back.
    i, q, y = v["posts"], v["tree"], v["y"]
    age = np.minimum(v["age"][q], .8)/.8
    arc = 1.58*age*(1-age)*f.knob["bounce"]
    where = v["last"][q]+.48+np.where(turn[q],arc,-arc)
    bead = np.abs(y-where)
    strength = np.exp(-v["age"][q]/.74)*visible[q]*s.hero_light
    lay(rgb,i,c["bead"],(bead<.245)*strength*1.35)
    lay(rgb,i,c["honey"],(bead<.37)*strength*.55*((q<2) | tip))
    rgb *= min(1.,.49+2.7*f.energy)
