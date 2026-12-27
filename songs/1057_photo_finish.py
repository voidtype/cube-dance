"""Time To Dance as a fencing film. Two foils climb the jambs and cross
above a white piste. The riff thrusts one point past the other, the snare
beats it aside and a coloured lamp awards the touch. When the music stops
the fencers salute. The drums coming back cut the film into stills, with
the blades exchanging ends between frames. The last bout is all red."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Time To Dance - SebastiAn Remix", "artist": "The Shoes/ANTHONIN TERNANT/SebastiAn", "bpm": 122.0, "seconds": 204}
SWATCHES = {"left": "#ff0616", "right": "#02e44b", "steel": "#7490ba",
            "tip": "#effaff"}
KNOBS = {"reach": Knob(1., .64, 1.28), "guard": Knob(1., .52, 1.74)}
PADS = {"riposte": Pad("fire","tip"), "switch": Pad("toggle","right")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # Unfold the two posts onto the overhead rail. There are two fencing
    # lines, one on each side of the truss, so a blade can pass its rival.
    j = np.flatnonzero((cube.posts | (cube.rails & (y>0))) & (z>.99))
    reach = np.where(cube.posts[j],np.sign(x[j])*(2-y[j]),x[j])
    i = np.flatnonzero(cube.rails & (y<0) & (z>-.99))
    piste = np.where(np.abs(x[i])<np.abs(z[i]),x[i],np.sign(x[i])*(2-z[i]))
    a = np.flatnonzero(cube.corners & (z>0))
    d = np.flatnonzero(cube.rails & (y>0) & (np.abs(z)<.99))
    return dict(score=Score(fade=False), hero=Hero("lead",314,1170),
                j=j, reach=reach, lane=z[j]>1.15, upright=cube.posts[j],
                i=i, piste=piste, stripe=np.abs(y[i])>1.15, front=z[i]>.99,
                a=a, lamp=(x[a]>0).astype(int), top=y[a]>0, brace=cube.diagonals[a],
                d=d, deep=1-z[d], hand=(x[d]>0).astype(int),
                t=0., k=9., sn=9., gap=9., note=9., cut=99., calm=0., armed=False,
                start=0, last=0, pitch=.5, low=0., side=0, turn=0, count=0,
                attack=np.zeros(2), lamps=np.zeros(2), still=np.zeros(2), cell=-1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",314,1170),t=0.,k=9.,sn=9.,gap=9.,note=9.,
                 cut=99.,calm=0.,armed=False,start=0,turn=0,count=0,cell=-1,low=0.)
        for key in ("attack","lamps","still"):
            v[key].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["k"] = 0. if e.kick else v["k"]+b
    v["sn"] = 0. if e.snap else v["sn"]+b
    v["gap"] += b
    v["note"] += b
    v["cut"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    # The deck calls most of this edit a single chorus. Wait for a
    # sustained loss of bass, then take the first real impact as the cut.
    quiet = e.drive<.27 or f.energy<.16
    v["calm"] = v["calm"]+b if quiet else 0.
    if v["calm"]>6:
        v["armed"] = True
    back = v["armed"] and (e.kick or e.beat) and e.rumble>.4 and (e.kick or e.drive>.52)
    if back and v["cut"]>16:
        v.update(cut=0.,count=v["count"]+1,start=e.beats,armed=False,cell=-1)
        v["lamps"][:] = 1.
    if s.drop and v["cut"]>32:
        v["start"] = e.beats
    n = e.beats-v["start"]
    alternate,high,act = n//8%2,n//16%2,(n//32)%4
    cut = v["cut"]
    splice = max(0.,min(1.,(12-cut)/3))
    go = max(s.drive,splice)
    rest = min(1.,v["calm"]/4)
    k,sn = v["k"],v["sn"]
    attack,lamps = v["attack"],v["lamps"]
    attack *= np.exp(-b/.47)
    lamps *= np.exp(-b/.95)
    thrust = h.note or (h.on and v["note"]>.23 and abs(h.pitch-v["pitch"])>.18)
    if thrust or f.pad["riposte"].pressed:
        who = int(h.pitch>.45)
        if who==v["last"] or f.pad["riposte"].pressed:
            who = 1-v["last"]
        v.update(note=0.,last=who,pitch=h.pitch)
        attack[who] = 1.
        if v["gap"]>.68 and (go>.42 or f.pad["riposte"].pressed):
            lamps[who],v["gap"] = 1.,0.
    if h.on:
        attack[v["last"]] = max(attack[v["last"]],.52*h.level)
    if e.snap:
        v["turn"] ^= 1
        attack[1-v["last"]] = max(.69,attack[1-v["last"]])
    if e.kick:
        v["side"] ^= 1
    # The bass advances both guards. A parry rolls one entire blade
    # across the two lanes. Hold successive exposures on the hard cuts.
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["t"]%1
    cell = n*2+int(phase>=.5)
    if v["cell"]!=cell:
        v["still"][:] = attack
        v["still"][cell%2] = 1.
        v["cell"] = cell
    chop = cut<16 or (act==3 and high and go>.6)
    swap = bool(alternate) ^ f.pad["switch"].active ^ bool(chop and (cell//2)%2)
    red = v["count"]>0 and cut>=8
    colours = (c["left"], c["left"] if red else c["right"])
    order = (1,0) if swap else (0,1)
    kicks = np.exp(-k/.38)
    slap = np.exp(-sn/.29)
    u,lane = v["reach"],v["lane"]
    blades = np.zeros((len(u),3),np.float32)
    points = np.zeros(len(u),np.float32)
    clearance = np.zeros(len(u),bool)
    for side,who in enumerate(order):
        along = u if side==0 else -u
        lunge = v["still"][who] if chop else attack[who]
        step = (v["side"]==who)*kicks
        block = (v["turn"]==who)*slap
        measure = .17*np.sin(v["t"]*1.57+side*np.pi)
        if chop:
            measure = .16*(cell%3-1)
        tip = -.75+.61*low+.23*go+measure+.26*step-.36*block
        tip += lunge*(.88+.26*v["pitch"])*f.knob["reach"]
        tip = min(1.32,tip*(1-rest)-rest*(1.18+.34*np.sin(v["t"]*.7+side)))
        gap = tip-along
        length = 1.19+.3*low+.16*high+.28*splice
        own = lane==bool(side ^ high ^ (block>.32))
        shaft = (gap>0)&(gap<length)&own
        glint = np.clip(1-6*np.abs(gap-.17-1.72*sn),0,1)*shaft
        guard = np.abs(gap-length)<(.118+.062*go)*f.knob["guard"]
        grip = (gap>length+.23)&(gap<length+.54)&own
        sleeve = (gap>length+.64)&(gap<length+.94+.38*low)&v["upright"]
        blades += c["steel"]*(shaft*(.54+.37*go+.27*splice)+grip*.56)[:,None]
        blades += colours[who]*(guard*(.62+.49*step+.31*splice)+sleeve*(.24+.41*go))[:,None]
        clearance |= (np.abs(gap)<.174+.072*lunge)
        point = (np.abs(gap)<.094+.059*lunge)*(.62+.76*lunge+.32*splice)
        points = np.maximum(points,point+.69*glint)
    blades[clearance] *= .08
    rgb[v["j"]] = blades
    # The long white piste has broken distance marks. The kick stamps
    # a pair of coloured footprints on it, then slides the front foot.
    x = v["piste"]
    distance = np.abs(x)
    ticks = np.abs(4*x-np.rint(4*x))<.107+.052*low
    piste = v["front"] & v["stripe"]
    mark = (ticks & ~v["stripe"])*(distance<1.14+1.17*go)
    paint = c["steel"]*(piste*(.38+.27*low)+mark*(.45+.49*e.air))[:,None]
    for side,who in enumerate(order):
        foot = .88-.56*low-.34*attack[who]
        if side==v["side"]:
            foot += .83*min(1.,k*1.32)-.15*kicks
        sole = (np.abs(distance-foot)<.16+.12*kicks) | (np.abs(distance-foot-.58)<.12)
        paint += colours[who]*(sole*((x>0)==side)*(.42+.47*go+.21*kicks))[:,None]
    rgb[v["i"]] = paint
    # A scoring lamp holds its colour through the next parry. The
    # electrical contact runs back from the lamp on the snare.
    award = lamps[::-1] if swap else lamps
    lamp = v["lamp"]
    colour = np.where(lamp[:,None]==0,colours[order[0]],colours[order[1]])
    hit = award[lamp]
    lit = (v["top"] | (hit>.47) | (splice>.5)) & (v["brace"] | (hit>.25) | (splice>.5))
    rgb[v["a"]] = colour*(lit*(.15+.92*hit+.78*splice))[:,None]
    z = v["deep"]
    spark = np.clip(1.5-3.3*np.abs(z-2.95*sn),0,1)*max(0.,1-sn)
    pulse = (np.abs(z-.8*low)<.19+.21*splice)*award[v["hand"]]
    wire = np.where(v["hand"][:,None]==0,colours[order[0]],colours[order[1]])
    rgb[v["d"]] = c["tip"]*(spark*(.57+.36*go))[:,None]+wire*(pulse*(.55+.4*go))[:,None]
    rgb *= (.89+.22*splice)*(.32+.68*(1-rest))
    rgb[v["j"]] += c["tip"]*points[:,None]
    rgb *= min(1.,.16+3.7*f.energy)
    if rest>.1:
        salute = np.abs(np.abs(u)-1.65-.49*np.sin(v["t"]*.72))<.32
        rgb[v["j"]] += c["steel"]*(salute*rest*.44)[:,None]
