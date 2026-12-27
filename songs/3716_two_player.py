"""Falling in Love. Two pixel players in wells with opposite gravity. Every
syllable moves one nearer to a match. The bass raises their uneven stacks.
At the drop the wells snap together, completed rows spill through the corners
and the pair fall in sync. After a lonely continue screen, both fall upwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Falling in Love", "artist": "No Mana/vowl./Leyla Diamondi", "bpm": 128.0, "seconds": 217}
SWATCHES = {"one": "#ff0750", "two": "#7220ff", "match": "#ff71bc", "eye": "#ffe7f4"}
KNOBS = {"pixels": Knob(1., .55, 1.23), "gravity": Knob(1., .5, 2.)}
PADS = {"join": Pad("hold","match"), "clear": Pad("fire","eye")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    p = np.flatnonzero(cube.posts)
    r = np.flatnonzero(cube.rails)
    q = np.flatnonzero(cube.corners)
    # Ten cells between corner pieces. The players carry a detachable second tile.
    along = np.where(abs(x[r])<abs(z[r]),x[r],z[r])
    height = y[p]*5.85+5
    u = along*5.85
    return dict(score=Score(), hero=Hero("voice",420,1120), p=p, r=r, q=q,
                left=x[p]<0, front=z[p]>0, rows=[np.floor(height), np.floor(10-height)],
                width=abs(height-np.floor(height)-.5),
                cross=abs(x[r])<abs(z[r]), u=u, cell=np.floor(abs(u)), gap=abs(u-np.floor(u)-.5), top=y[r]>0, back=z[r]<0,
                end=x[r]<0, corner=x[q]<0, high=y[q]>0, diag=cube.diagonals[q], near=z[q]>0,
                step=0, voice=9., beat=0., start=0, replay=False, kick=9., clap=9.,
                clear=99., bass=0., player=0, row=np.array([1,3]), pitch=.5, clock=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",420,1120), step=0, voice=9., beat=0., start=0, replay=False,
                 kick=9., clap=9., clear=99., bass=0., player=0, row=np.array([1,3]), pitch=.5, clock=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, replay=s.drops>=2, beat=0., step=0)
        if f.track and f.track.phrase:
            v["replay"] = any(p.kind=="chorus" and p.time<(f.track.elapsed or 0)-12*s.span
                              for p in f.track.phrases)
    n = e.beats-v["start"]
    turn = n//8%2
    swap = n//16%2
    scene = s.scene%3
    win = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,win)
    paired = (s.storm>.59 and s.drops>0 and go>.4) or f.pad["join"].held
    v["clock"] += b
    v["beat"] += b*f.knob["gravity"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["clear"] += b
    if s.drop or f.pad["clear"].pressed or (paired and e.beat and n%8==0):
        v["clear"] = 0.
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.17))
    low = v["bass"]
    v["voice"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.175 and v["voice"]>.27):
        v.update(voice=0., pitch=h.pitch, step=v["step"]+1, player=1-v["player"])
        j = v["player"]
        v["row"][j] = (v["row"][j]+1+int(h.pitch>.65))%7
        if v["row"].sum()==9 and not paired:
            v["row"][j] -= 1
    one,two = (c["two"],c["one"]) if swap else (c["one"],c["two"])
    emph = max(np.exp(-v["voice"]/.39),h.level)
    opening = min(1.,max(0.,s.togo/9))
    age = v["clear"]
    size = f.knob["pixels"]
    # Rail scores count in towards the middle. Kick shoves two feet along
    # the footer, clap sends the award across the opposite rail in steps.
    r = v["r"]
    u,top,cross = v["u"], v["top"]^v["replay"], v["cross"]
    front = cross & ~v["back"]
    cell = v["cell"]
    pix = v["gap"]<.33*size
    k = v["kick"]
    jump = abs(cell-max(0,4-int(7*k)))<1.1
    shoe = (~top)*jump*max(0.,1-k)*(.35+.72*go)
    clap = v["clap"]
    prize = (abs(u*(-1 if turn else 1)+4-min(9,int(13*clap)))<1.65)*top*max(0.,1-clap)*go
    # A pair of health bars with a missing last pixel until the players meet.
    life = 1+(v["step"]//2)%4
    charge = np.where(top,cell>=5-life,cell<1+int(4*low))
    if paired:
        charge = (cell+int(v["beat"]*2))%3!=1 if scene==0 else (cell<=int(low*5))
    level = np.where(front,1.,np.where(cross,.11*win,.14+.6*go))
    bank = charge*pix*(.39+.34*go+.26*win)*level
    if not paired:
        bank[~cross] *= .19
    bank = np.maximum(bank,shoe*level)
    bank[~cross & (v["end"]==bool(turn))] *= .12
    # The active player sends a score along one depth rail on each syllable.
    # In the replay the score comes back along the opposite rail as a reply.
    step = int(v["voice"]*7)
    courier = (~cross) & (v["end"]==bool(v["player"])) & (top==bool(turn))
    courier &= abs(u-4+step)<1.65
    bank = np.maximum(bank, courier*pix*(.49+.4*go))
    if v["replay"]:
        reply = (~cross) & (v["end"]!=bool(v["player"])) & (abs(u+4-step)<1.6)
        bank = np.maximum(bank, reply*pix*.77)
    # Hats light the two outside score digits in the gaps between kicks.
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,e.air*3)
    bonus = (~cross)*pix*(cell==3)*hat
    split = np.where(cross,u<0,v["end"])
    glint = prize*level+bonus*.82
    award = np.zeros_like(u)
    if age<2.3:
        payout = (abs(abs(u)-int(5*age))<1.35)*pix*min(1.,2.3-age)
        award = payout*level*.78
    for channel in range(3):
        rgb[r,channel] = (np.where(split,one[channel],two[channel])*bank+
                          c["match"][channel]*glint+c["eye"][channel]*award)

    # Corner lives. The backbeat changes a hollow square to a cross.
    q = v["q"]
    select = (v["corner"]==bool(v["player"])) ^ v["high"]
    shape = v["diag"] == (clap<.39)
    power = shape*(select | paired)*(.38+.42*go+.17*win)*np.where(v["near"],1.,.22*win)
    rgb[q] += one*(power*v["corner"])[:,None]+two*(power*~v["corner"])[:,None]

    p = v["p"]
    left,near = v["left"],v["front"]
    down = np.full(len(p), not v["replay"]) if paired else left ^ bool(turn)
    row = np.where(down,v["rows"][1],v["rows"][0])
    pixel = v["width"]<.29*size
    # The bass is a pile of blocks. A cleared row opens a hole which
    # races back up both wells. The replay leaves alternate rows behind.
    pile = 1+int(4.6*low)+left*turn
    if paired:
        pile += int(2*win)
    full = (row>=10-pile)*pixel
    if age<2.5:
        full &= abs(9-row-int(age*5))>1
    if scene==1 and paired:
        full &= (row+n)%3!=1
    depth = np.where(near,1.,win*.46+.32*go*(left==bool(turn)))
    score = full*depth*(.37+.4*go+.19*win)
    rgb[p] += one*(score*left)[:,None]+two*(score*~left)[:,None]
    if paired and v["replay"]:
        # The bottom blocks fly up to make a second, upside-down stack.
        echo = (row<1+int(3*low))*pixel*depth
        rgb[p] += c["match"]*(echo*.61)[:,None]
    if age<2.5:
        rgb[p] += c["match"]*((row==9-int(age*5))*depth*pixel)[:,None]
    rgb *= s.light*(.21+.79*opening)
    # Singing advances alternate players. At a match they drop as one,
    # switching their trailing blocks on every note, even during free fall.
    if paired:
        at = np.full(len(p),int((v["beat"]*(3 if turn else 2))%9))
        if scene==1:
            at = np.where(left,at,8-at)
    else:
        at = np.where(left,v["row"][0],v["row"][1])
        if s.togo<8:
            at = np.where(left,4,5)
    active = (left==(v["player"]==0)) | paired
    face = (row==at)*(v["width"]<.45*size)
    tail = (row==at+np.where((at==0)|((at<8)&active),1,-1))*pixel
    eye = face*(v["width"]<.29)*active
    light = np.where(near,1.,.32*win)*s.hero_light
    actor = (face+.67*tail)*light*(.55+.31*active+.29*emph)
    rgb[p] *= (1-.97*((abs(row-at)<=1)|tail)*near)[:,None]
    rgb[p] += one*(actor*~left)[:,None]+two*(actor*left)[:,None]
    rgb[p] += c["eye"]*(eye*light*(.63+.58*emph))[:,None]
    rgb *= min(1.,.17+3.3*f.energy)
