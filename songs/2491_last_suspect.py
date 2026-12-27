"""Guess who. Three portraits to a rail, each with two bone-white eyes.
The questions knock them down a few at a time, leaving the tan backs showing.
At the drop they all slam flat except one. A single enormous eyeless mask
takes its place, changing seats with the bass. Next round it folds around a corner."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Black Mask", "artist": "Soulji", "bpm": 120.0, "seconds": 251}
SWATCHES = {"bone": "#ffeed7", "tan": "#ee8a48", "felt": "#b21209",
            "grey": "#827876", "rim": "#ff3413"}
KNOBS = {"Hinge": Knob(1.,.45,1.85), "Mask": Knob(1.,.6,1.34)}
PADS = {"Accuse": Pad("fire","rim"), "Reset": Pad("fire","bone")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # Clockwise from the top row. Depth rows extend behind each hinge.
    rows = ((cube.rails&(y>0)&(z>.96), x), (cube.posts&(x>0)&(z>0),-y),
            (cube.rails&(y<0)&(z>.96), -x), (cube.posts&(x<0)&(z>0), y))
    idx,along,bank = [],[],[]
    for j,(mask,u) in enumerate(rows):
        i = np.flatnonzero(mask)
        idx.append(i)
        along.append(u[i])
        bank.append(np.full(len(i),j))
    for j,(a,b) in enumerate(((-1,1),(1,1),(1,-1),(-1,-1))):
        i = np.flatnonzero(cube.rails & (a*x>.96)&(b*y>.96)&(abs(z)<=1.001))
        idx.append(i)
        along.append(-z[i])
        bank.append(np.full(len(i),j+4))
    i,u,row = np.concatenate(idx),np.concatenate(along),np.concatenate(bank)
    cell = np.minimum(2,np.maximum(0,((u+1)*1.5).astype(int)))
    tile = row*3+cell
    corner = np.flatnonzero(cube.corners & (z>0))
    hinge = np.where(y[corner]>0, (x[corner]>0).astype(int), 2+(x[corner]<0))
    return dict(hero=Hero("bass",54,255), question=Hero("lead",300,570), score=Score(),
                i=i, u=u, row=row, tile=tile, local=(u+1)*1.5-cell,
                outside=(np.maximum(abs(x[i]),abs(y[i]))>1.17), front=row<4,
                corner=corner, hinge=hinge, cross=cube.diagonals[corner],
                up=np.ones(24,np.float32), want=np.ones(24,np.float32),
                count=0, start=0, last=-1, suspect=0, bang=9., snap=9., kick=9.,
                turn=0, hot=0., low=0., clock=0., stare=0, reset=0., clack=0)


def light(rgb,i,tone,alpha):
    j = np.flatnonzero(alpha>.006)
    rgb[i[j]] += tone*alpha[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",54,255), question=Hero("lead",300,570), count=0,
                 start=0,last=-1,suspect=0,bang=9.,snap=9.,kick=9.,turn=0,
                 hot=0.,low=0.,clock=0.,reset=0.,clack=0)
        v["up"][:] = v["want"][:] = 1.
    h,q = v["hero"],v["question"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    q.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats, turn=s.drops, suspect=0, hot=1., bang=0., last=-1, reset=0.)
        if f.track and f.track.phrase:
            v["turn"] = max(s.drops,sum(p.kind=="chorus" and (not m or f.track.phrases[m-1].kind!="chorus")
                             for m,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.08))
    n = e.beats-v["start"]
    quarter = n//8
    act = (s.scene+v["turn"])%4
    reverse = quarter%2
    second = v["turn"]%2==0 and v["turn"]>0
    slam = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,slam)
    v["clock"] += b
    v["kick"] = 0. if s.drop or e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["clack"] += 1
    v["bang"] += b
    v["hot"] *= np.exp(-b/.51)
    v["reset"] = max(0.,v["reset"]-b)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    if f.pad["Reset"].pressed:
        v["reset"] = 4.
        v["want"][:] = 1.
    guess = f.pad["Accuse"].pressed
    if guess or (h.note and go>.42 and not s.drop):
        # Hard bass stabs jump across the table, soft ones move one seat.
        advance = 2 if h.pitch>.45 else (3 if reverse else 1)
        v.update(suspect=(v["suspect"]+advance)%4, hot=1.)
        if guess:
            v["bang"] = 0.
    reveal = (s.since<16 or (v["turn"] and go>.45 and (quarter%4 in (0,3) or s.storm>.7))
              or v["bang"]<2) and not v["reset"]
    # Rounds change the order of elimination. Never erase the last pair
    # of eyes before the answer. New questions leave the hinge swinging.
    want = v["want"]
    if quarter!=v["last"]:
        v["last"] = quarter
        v["count"] = 0
        want[:] = 1.
    if reveal and (slam or v["bang"]<2):
        want[:] = 0.
    elif q.note or guess:
        v["count"] += 1
        step = (5,7,11,1)[act]
        k = (v["count"]*step+quarter*3)%12
        v["stare"] = k
        if want[:12].sum()<=3:
            want[:] = 1.
        want[k] = want[12+k] = 0.
        if q.pitch>.54 or reverse:
            want[(k+6)%12] = 0.
    up = v["up"]
    speed = .095 if slam else .18 if s.calm<4 else .46
    up += (want-up)*(1-np.exp(-b*f.knob["Hinge"]/speed))
    i,row,tile,front = v["i"],v["row"],v["tile"],v["front"]
    u,x = v["u"],v["local"]
    k,a = v["kick"],v["snap"]
    low,hot = v["low"],v["hot"]
    # Fold the pair of eyes down to the pivot. The kick tips the bottom
    # row towards you and the snare knocks the two banks of posts apart.
    swing = max(0.,1-k/.64)
    clap = max(0.,1-a/.78)
    lift = up[tile]*(1-.74*swing*(row==2)-.56*clap*((row==1)|(row==3)))
    pivot = np.where((row+reverse)%2==0,x,1-x)
    gaze = .12+lift*.47+.055*np.sin(v["clock"]*1.63)
    eyes = (abs(abs(pivot-gaze)-.139*lift)<.071)&(lift>.22)
    mount = ((pivot>.055)&(pivot<.145)) | (abs(pivot-.17-.68*lift)<.053)
    # In the quiet rounds just one row faces the questioner head on.
    # The neighbouring portraits turn in profile, leaving their eyes.
    out = v["outside"]
    profile = (row != (quarter+act)%4)&front&(go<.42)
    mount &= ~profile | out
    depth = np.where(front,1.,.16+.40*go)
    if s.opened<12 and not v["turn"]:
        depth = depth*np.where(front,1.,.16)
    # With the portraits face down the tan card backs catch a red light.
    width = min(.365,.14+.18*low+.062*slam)
    back = (abs(x-.5)<width)&(lift<.46)&(out | (go>.55))
    light(rgb,i,c["grey"],mount*depth*(.39+.34*go)*(1-.73*slam))
    light(rgb,i,c["tan"],back*depth*(.42+.34*go+.11*slam))
    # The red lining becomes visible between the fallen cards. It swaps
    # between the inner and outer strips with every second question.
    seam = (abs(x-.5)>.39)&(out==bool(reverse))&(lift<.35)
    light(rgb,i,c["felt"],seam*depth*(.35+.6*low))
    light(rgb,i,c["bone"],eyes*depth*(.74+.24*q.level))
    light(rgb,i,c["rim"],(tile==v["stare"])*q.level*lift)
    # A kick sweeps the lower hinges, the clap travels up alternate
    # uprights. The hat catches only the brass pins on the depth rows.
    if k<.8:
        shove = abs(abs(u)-1.33*k)<.32
        light(rgb,i,c["rim"],shove*((row==2)|(row>=6))*go*(1.16-k))
    if a<.83:
        strike = abs(u*(1-2*(row==3))+1-a*2.62)<.47
        light(rgb,i,c["bone"],strike*((row==1)|(row==3))*go*(1-a))
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,3.5*e.air)
    light(rgb,i,c["bone"],(pivot<.17)*~front*hat)
    j,corner = v["corner"],v["hinge"]
    stamp = (corner%2==v["clack"]%2)
    light(rgb,j,c["felt"],v["cross"]*stamp*(.32+.66*low))
    light(rgb,j,c["tan"],(~v["cross"])*~stamp*go*(.19+.78*clap))
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    # One solid black cutout between bright brackets. Second time round
    # it bends onto the next row, swallowing the intervening corner.
    if reveal:
        seat = v["suspect"]
        one = row==seat
        mask = one | ((row==(seat+1)%4)&second)
        gap = abs(u) if not second else np.where(one,(1-u)*.5,(u+1)*.5)
        edge = min(.82,(.37+.23*low+.13*hot)*f.knob["Mask"])
        rgb[i[mask]] = 0.
        light(rgb,i,c["rim"],mask*(gap>edge)*(.79+.31*hot+.24*slam))
        light(rgb,i,c["bone"],mask*(abs(gap-edge)<.074)*(.82+.2*hot))
        ends = (corner==seat)|(corner==(seat+(2 if second else 1))%4)
        if second:
            rgb[j[corner==(seat+1)%4]] = 0.
        light(rgb,j,c["rim"],ends*(.64+.32*low))
        light(rgb,j,c["bone"],ends*v["cross"]*hot)
    rgb *= min(1.,.13+3*f.energy)
