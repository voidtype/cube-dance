"""Three gold steps on a midnight dance floor. Each copy closes half of
the remaining gap to the same corner. A high note picks out a different
copy in ivory. Only at the drop do all three reach the junction, trade
lanes and fan out again. A second trio answers from the opposite corner."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Don't Stop 'Til You Get Enough", "artist": "Michael Jackson", "bpm": 119.21, "seconds": 364}
SWATCHES = {"gold":"#ffb710", "heel":"#ff7200", "silk":"#fff5c6",
            "night":"#0c24a9", "tile":"#0864ff"}
KNOBS = {"stride": Knob(1,.55,1.3), "swing": Knob(1,0,1.85)}
PADS = {"trade": Pad("fire","gold"), "duet": Pad("toggle","tile")}
FRONT = (3,7,5,1)


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    vertical = cube.posts
    side = cube.rails & (abs(x)>abs(z))
    along = np.where(vertical,y,np.where(side,z,x))
    i = np.flatnonzero(~cube.corners)
    # A row of polished tiles under each path, alternating faces of
    # the truss on opposite sides of a grout line.
    outer = ((abs(cube.xyz)>1.24).sum(1)>=2)
    key = ((along[i]+1)*4.5).astype(int)
    paths = {}
    for corner in FRONT:
        paths[corner] = []
        for turn in (4,2,1):
            idx,d = cube.route(corner,corner^turn)
            # Split the corner between the arms so a meeting never
            # triples the intensity at the join.
            keep = ~cube.corners[idx]
            paths[corner].append((idx[keep],d[keep],outer[idx[keep]]))
    return dict(score=Score(), hero=Hero("voice",360,1170), paths=paths,
                tiles=(i, along[i], key, outer[i], y[i]<0, z[i]>.72, side[i]),
                kick=9., clap=9., note=9., second=False, fire=99., voice=0, last=0.,
                low=0., floor=0, phase=0., turn=0, start=0, hand=1,
                steps=np.zeros(3), call=np.zeros(3))


def ease(t):
    t = max(0.,min(1.,t))
    return t*t*(3-2*t)


def render(f,rgb):
    q,c = f.state,f.colour
    if f.discontinuity:
        q.update(hero=Hero("voice",360,1170),kick=9.,clap=9.,note=9.,second=False,
                 fire=99.,voice=0,low=0.,phase=0.,turn=0,start=0,hand=1)
        q["call"].fill(0)
        q["steps"].fill(0)
    h = q["hero"]
    s = q["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    q["phase"] += dt
    q["note"] += dt
    q["fire"] += dt
    q["kick"] = 0. if e.kick else q["kick"]+dt
    q["clap"] = 0. if e.snap else q["clap"]+dt
    q["low"] += (e.rumble-q["low"])*(1-np.exp(-dt/.18))
    if e.beat:
        q["phase"] = 0.
    if e.kick:
        q["floor"] ^= 1
    if e.snap:
        q["hand"] *= -1
    if s.drop or f.pad["trade"].pressed:
        # Finish the approach at the SAME corner even if the downbeat
        # starts a new phrase. Later choruses trade in canon.
        q.update(fire=0.,kick=0.,start=e.beats,phase=0.)
        if s.drop:
            q["second"] = s.drops%2==0
            if f.track and f.track.phrase and f.track.elapsed is not None:
                q["second"] = any(p.kind=="chorus" and p.time<f.track.elapsed-8*s.span
                                  for p in f.track.phrases)
    count = e.beats-q["start"]
    phrase = count//8
    mode = (count//32+s.drops)%4
    flash = max(0.,min(1.,(11-q["fire"])/3))
    go = max(s.drive,flash)
    low = q["low"]
    q["call"] *= np.exp(-dt/.48)
    if h.note or (h.on and abs(h.pitch-q["last"])>.21 and q["note"]>.25):
        q["voice"] = (q["voice"]+(1 if h.pitch>.35 else 2))%3
        q["note"],q["last"] = 0.,h.pitch
        q["call"][q["voice"]] = 1.
    power = min(1.,.18+3*f.energy)
    hold = .2+.8*min(1.,max(0.,s.togo/8))
    light = power*s.light*hold
    # Bass trades the blue squares between the inner and outer rods.
    # The kick fans a pair of taps over the floor. The answering clap
    # runs across the lintel and up one side in the opposite direction.
    i,x,key,outer,lowhalf,front,side = q["tiles"]
    k,clap = q["kick"],q["clap"]
    pattern = ((key+q["floor"]+side+phrase)%2==0)
    grout = abs(np.sin((x+1)*4.5*np.pi))>.68
    tile = pattern & grout & ((outer==(low>.52)) | (flash>.35))
    blue = (.21+.66*go)*(.39+.64*low)*light
    rgb[i[tile & (front|side)]] += c["night"]*blue
    beat = abs(abs(x)-min(1.2,1.74*k))<.16+.12*low
    tap = beat & lowhalf & (k<.7) & (front | (side & (q["floor"]==1)))
    rgb[i[tap]] += c["tile"]*light*(.15+.78*go)
    clap_band = abs(x*q["hand"]+.73-2.7*clap)<.25
    rgb[i[~lowhalf & clap_band & (front | side)]] += c["tile"]*light*(.25+.76*go)
    # A string of cut glass across the side rails catches the hats.
    hat = min(1.,e.air*3)*max(0.,1-abs(q["phase"]-.52)*5)
    rgb[i[side & ~pattern & outer & grout]] += c["silk"]*(hat*go*light*.74)

    # Each invitation comes from a different front corner. On the last
    # bar hold the one already in view, with just a heel left outside it.
    if e.beat and count%(4 if flash else 8)==0 and s.togo>4 and q["fire"]>1:
        q["turn"] += (1,3,2,1)[mode]
    home = q["turn"]%4
    duet = bool((s.drops and s.storm>.63) or flash or (mode==2 and go>.6))
    duet ^= f.pad["duet"].active
    # In the break the steps wait for one another. In the verse the lead
    # takes a full beat and the followers slide on the swung offbeats.
    t = count%8 + min(1.,q["phase"])
    trade = q["fire"]<8 or (duet and s.storm>.67)
    for j in range(3):
        delay = ((j+phrase)%3)*.32*f.knob["swing"]
        u = max(0.,t-delay)
        if trade:
            # Pass through the corner every four beats. The second
            # time around the high voice breaks away from the others.
            u = q["fire"]%4
            goal = (.82-.12*j)*np.sin(np.pi*u/4)**2
            if q["second"]:
                goal = (.79-.09*j)*np.sin(np.pi*u*(1+j)/4)**2
        else:
            w = min(4.,u if u<4 else 8-u)
            if s.togo<4:
                w = 4-max(0.,s.togo)
            step = int(w)
            gap = .7*2**(-step)*(1-.5*ease((w-step)*2.6))
            goal = .135+gap*f.knob["stride"]+.036*q["call"][j]
        q["steps"][j] += (goal-q["steps"][j])*(1-np.exp(-dt/.075))
    if s.drop or f.pad["trade"].pressed:
        q["steps"].fill(0)
    swap = int(q["fire"]//4) if trade else phrase//2
    for partner in range(1+int(duet)):
        corner = FRONT[(home+2*partner)%4]
        gain = 1. if not partner else .54+.32*flash
        meeting = min(q["steps"])<.15 and trade
        brace = f.cube.corner[corner]
        rgb[brace] += (c["gold"] if meeting else c["night"])*gain*light*(1. if meeting else .48+.4*low)
        for lane,(idx,d,outer) in enumerate(q["paths"][corner]):
            if s.opened<8 and not s.drops and q["fire"]>16 and lane!=1:
                continue
            j = (lane+swap+partner)%3
            p = q["steps"][j]
            if partner and not trade:
                p = .96-p
            call = q["call"][j]
            r = d-p
            # Two separated shoes and a narrow highlight in the leading one.
            size = .058+.022*go+.036*call+.027*flash
            toe = abs(r)<size
            heel = abs(r-size-.07)<.044
            wake = (r>size+.14) & (r<size+.21+.09*low) & outer
            rgb[idx[wake]] += c["tile"]*(go*gain*light)
            rgb[idx[heel]] = c["heel"]*(.58+.42*go)*gain*light
            gold = (.7+.19*go+.21*call)*power*gain*s.hero_light
            rgb[idx[toe]] = c["gold"]*gold
            if call>.1:
                rgb[idx[abs(r)<size*.67]] += c["silk"]*min(1.,call*1.55)*gold
    f.light("trade",c["gold"],.25+.75*flash)
