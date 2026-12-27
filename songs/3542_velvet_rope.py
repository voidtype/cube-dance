"""Le Freak at the door. A red rope slung in a U between brass stanchions
rises out of reach of the little silver heels. Each guitar chop flicks a clasp.
The kick plants a shoe and the snare opens a slit onto a tawny dance floor.
On the chorus the clasps pop off, chasing the rope over the lintel. Next time
both loose ends skip towards each other, and finally the whole entrance dances,
brass hips brushing past a swinging loop of velvet."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Le Freak", "artist": "CHIC", "bpm": 118.49, "seconds": 331}
SWATCHES = {"velvet":"#f50832", "brass":"#ff9f16", "room":"#e45108", "heel":"#ecfaff", "silk":"#ffae85"}
KNOBS = {"sag":Knob(.44,.16,.72), "swing":Knob(1,.35,1.8)}
PADS = {"unclip":Pad("fire","velvet"), "strut":Pad("hold","heel")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    # Unroll the proscenium from bottom centre, clockwise in edge lengths.
    loop = np.zeros(cube.n,np.float32)
    for j,(a,b) in enumerate(((1,5),(5,7),(7,3),(3,1))):
        i,u = cube.route(a,b)
        loop[i] = j+np.clip((u-.08)/.84,0,1)-.5
    for j,a in enumerate((1,5,7,3)):
        loop[cube.corner[a]] = j-.5
    # Use the exact routes to include the outermost rods of the front truss.
    face = np.unique(np.concatenate([cube.route(a,b)[0] for a,b in ((1,5),(5,7),(7,3),(3,1))]))
    room = np.setdiff1d(np.flatnonzero((z>-.7)|cube.posts|cube.diagonals),face)
    post = np.flatnonzero(cube.posts&(z>0))
    floor = np.flatnonzero(cube.rails&(y<0)&(z>.80)&(abs(x)<.81))
    def norm(a):
        return (a-a.min())/np.ptp(a)
    return dict(hero=Hero("stab",380,1650), score=Score(), face=face, arc=loop[face],
                post=post, height=norm(y[post]), hand=np.sign(x[post]),
                foot=floor, tread=norm(x[floor]), room=room, diag=cube.diagonals[room],
                depth=z[room], across=x[room], up=y[room], outer=(abs(y[face])>.96)|(abs(x[face])>.96),
                tick=0., heel=8., clap=8., free=99., side=1, toss=1, bar=0, round=0,
                chop=np.zeros(2), sway=0., low=0., hip=0., step=0)


def band(d,r):
    return np.clip((r-np.abs(d))*45+.5,0,1)


def paint(rgb,i,tone,amount):
    lit = np.flatnonzero(amount>.01)
    if len(lit):
        rgb[i[lit]] += tone*amount[lit,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",380,1650), heel=8.,clap=8.,free=99.,round=0,bar=0,hip=0.,low=0.)
        v["chop"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["tick"] += b
    if s.drop:
        v.update(round=s.drops,bar=e.beats,sway=0.)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["round"] = max(1,sum(p.kind=="chorus" and (i==0 or ps[i-1].kind!="chorus")
                                    for i,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)))
    if e.kick or s.drop:
        v["side"] *= -1
        v["step"] += 1
        v["heel"] = 0.
    else:
        v["heel"] += b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["free"] = 0. if s.drop or f.pad["unclip"].pressed else v["free"]+b
    t = v["free"]
    open_door = min(1.,max(0.,10-t))
    n = e.beats-v["bar"]
    dance = max(open_door,s.storm if v["round"] else 0.)
    loose = dance>.62
    go = max(s.drive,.64*e.drive,open_door)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    low = v["low"]
    v["chop"] *= np.exp(-b/.40)
    if h.note:
        v["toss"] *= -1
        v["chop"][int(v["toss"]>0)] = 1.
    if s.drop:
        v["chop"][:] = 1.
    k,cl = v["heel"],v["clap"]
    foot = max(0.,1-k)**2
    side = v["side"]
    v["hip"] += (side*(.07+.15*low)-v["hip"])*(1-np.exp(-b/.21))
    v["sway"] += b*f.knob["swing"]*(.36+.28*low+.38*foot)
    spin = v["sway"]
    phase = v["tick"]*np.pi
    sway = np.sin(phase*.5)
    change = n//8%2
    mode = (max(1,v["round"])-1+s.scene)%3
    # Beyond the bouncer. Angled slashes through the side walls, with a door
    # that opens outwards on the snare. Hihat glints in the corner lacing.
    i = v["room"]
    z,x,y = v["depth"],v["across"],v["up"]
    gap = z+.34*x*np.sin(phase*.25)+y*(.42 if change else -.44)
    light = band(gap+.34-.63*np.sin(min(cl,1.)*np.pi),.073+.17*e.crack+.07*dance)
    back = band(y+.36*x-.5*sway,.09+.10*low)*(z<-.7)
    door = np.maximum(light,back)*(.26+.34*go+.17*dance)
    if loose:
        # Each end flies round one side of the dance floor.
        curve = x*.5+z*.56+y*.26
        spill = band(curve-.88*np.cos(spin*2.4),.15+.09*open_door)
        paint(rgb,i,c["velvet"],spill*dance*.67)
    paint(rgb,i,c["room"],door)
    glint = v["diag"]*(x*side>0)*(y*(1-2*change)>0)*e.air
    paint(rgb,i,c["silk"],glint*(.26+.54*go))

    # Two brass stanchions. The shafts flex in opposite directions under
    # the bass, then bump together. Their black waists slide up to the beat.
    i,u,r = v["post"],v["height"],v["hand"]
    hip = .47+(r if not change else 1)*v["hip"]+.09*sway
    waist = band(u-hip,.115+.06*low)
    plinth = band(u-.08,.048+.042*foot)
    shoulder = band(u-hip-.18,.042+.06*e.crack)
    brass = np.maximum(plinth,waist+.72*shoulder)*(.46+.36*go+.22*open_door)
    rgb[i] += c["brass"]*brass[:,None]

    # The rope sags along the floor and climbs the posts. Its centre rides
    # round the front on release. In the duet the two halves peel apart.
    i,a = v["face"],v["arc"]
    d = a-4*np.rint(a/4)
    lift = f.knob["sag"]+.17*foot+.09*sway
    if not loose:
        # Tug one side higher on alternate phrases.
        d += (.14+.11*change)*np.sin(phase*.25)
    else:
        lift += .53*max(0.,1-t/1.4)**2
        if mode==0:
            d = a-spin*.73-.24
        elif mode==1:
            d = abs(d)-.87*(1-np.cos(spin*1.9))
            lift *= .58
        else:
            d = a-1.47*np.sin(spin*1.55)
        d = d-4*np.rint(d/4)
    left,right = v["chop"]
    reach = .49+lift+.18*np.where(d>0,right,left)+.12*v["hip"]*np.sign(d)
    from_end = reach-abs(d)
    strand = (from_end>.055)&(from_end<.39+.21*dance)
    # A single narrow strand runs between the heavy tassels.
    thread = (from_end>=.39+.21*dance)&v["outer"]
    twist = .65+.26*np.sin(22*d-3*spin)
    red = strand*twist+thread*(.32+.3*low)
    rgb[i[strand]] *= .16
    paint(rgb,i,c["velvet"],red*(.82+.34*go+.3*open_door))
    if open_door:
        paint(rgb,i,c["silk"],band(from_end-.22,.052)*open_door)
    rgb *= s.light*(.27+.73*min(1.,max(0.,s.togo/8)))
    # A pluck runs away from the struck clasp, cream at the tip.
    struck = np.where(d>0,right,left)
    cap = band(from_end,.065+.06*struck)
    flash = band(from_end-.55*(1-struck),.07)*struck
    paint(rgb,i,c["brass"],cap*(.66+.42*h.level)*s.hero_light)
    paint(rgb,i,c["heel"],(flash+.6*cap*struck)*s.hero_light)
    # The shoe has a separate heel and toe. Each successive kick walks it
    # closer to the middle, before the snare sends it skidding back.
    i,u = v["foot"],v["tread"]
    shoe = .5+side*(.33-.078*(v["step"]%4)+.06*e.crack)
    shoe += .09*np.sin(phase*2) if f.pad["strut"].held else 0.
    heel = band(u-shoe-.09*side,.038)
    toe = band(u-shoe+.078*side,.09)
    strike = max(np.exp(-k/.44),float(f.pad["strut"].held))
    rgb[i] += c["heel"]*((toe+heel)*strike*s.hero_light)[:,None]
    rgb *= min(1.,.18+f.energy*3.5)
