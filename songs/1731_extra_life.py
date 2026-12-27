"""A cherry block with one blue eye plays a platform game on the front truss.
A stack of grey bricks falls on him. He eats a lemon cube, splits into little
copies and comes back huge. The first drop punches a hole in the ceiling and
unfurls a three-block cape. On the second the ceiling becomes the floor and
there are two of him, smashing the level from opposite ends."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "8 Bit Superhero - Original Mix", "artist": "Excision, Datsik", "bpm": 174.0, "seconds": 296}
SWATCHES = {"cherry":"#ff1020", "eye":"#088aff", "brick":"#818ba0", "cape":"#ff5403",
            "lemon":"#ffe630", "punch":"#fff2b9"}
KNOBS = {"jump": Knob(1,.4,1.55), "cape": Knob(1,.25,1.5)}
PADS = {"smash": Pad("fire","punch"), "clone": Pad("hold","eye")}


def setup(cube):
    # Tile 0 is the bottom left corner. Tile 8 is bottom right, 16 top right.
    x,y,z = (cube.xyz/1.3).T
    tunnel = cube.rails & (abs(z)<abs(x))
    flat = np.where(abs(x)>abs(y),np.where(x>0,12+4*y,28-4*y),
                    np.where(y>0,20-4*x,4+4*x))
    edge = np.rint(flat).astype(int)%32
    lane = (x>0)*1 + (y>0)*2
    row = np.clip((4-4*z).astype(int),0,7)
    cells = np.where(tunnel,64+8*lane+row,edge+32*(z<0))
    # Black gutters between blocks. A corner owns its whole crossed square.
    ink = np.where(tunnel,abs(3.5-4*z-row)<.435,
                   (abs(flat-np.rint(flat))<.433)|cube.corners)
    return dict(hero=Hero("lead",335,1190), score=Score(), tile=cells, ink=ink.astype(np.float32)[:,None],
                board=np.zeros((96,3),np.float32), kick=9., punch=9., note=9., side=0,
                step=0, coin=5, height=0, block=0, start=0, world=0, t=0., bass=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",335,1190), kick=9., punch=9., note=9., side=0,
                 step=0, coin=5, height=0, block=0, start=0, world=0, t=0., bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,world=s.drops,side=0,step=0)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["world"] = sum(p.kind=="chorus" and (not i or ph[i-1].kind!="chorus")
                             for i,p in enumerate(ph) if p.time<=f.track.elapsed+.2*s.span) or s.drops
    n = e.beats-v["start"]
    big = s.since<12 or (s.drops>0 and s.storm>.62)
    inverted = v["world"]%2==0 and v["world"]>0
    mode = (s.scene + 2*inverted)%4
    go = max(s.drive, float(s.since<10))
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.17))
    low = v["bass"]
    if e.kick or s.drop:
        v["kick"] = 0.
        v["step"] += 1
    if e.snap or s.drop or f.pad["smash"].pressed:
        v["punch"] = 0.
        v["side"] ^= 1
    if h.note or (h.on and v["note"]>.32 and abs(round(h.pitch*7)-v["height"])>=2):
        v["height"],v["note"] = round(h.pitch*7),0.
        v["coin"] = (v["coin"]+3+v["height"])%8
        v["block"] += 1
    k,p = v["kick"],v["punch"]
    side = v["side"] ^ (n//8%2)
    # Eight-step jump, falling twice as fast as it rises.
    jump = round(6*max(0.,1-(1.6*k-.97)**2)*f.knob["jump"])
    leap = min(8,jump)
    hit = max(h.level, np.exp(-v["note"]/.48))
    tiles = v["board"]
    tiles.fill(0)
    face = tiles[:32]
    if inverted:
        face = np.roll(face,16,axis=0)
    back = tiles[32:64]
    tunnels = tiles[64:].reshape(4,8,3)
    # Low end extrudes a hard stack from the side of the level. A punch
    # blows the opposite stack backwards in two separated pieces.
    for j,row in enumerate(tunnels):
        upper = (j>=2)^inverted
        active = (j%2==side)^upper
        shift = (int(p*8) if upper else leap)%8
        amount = 1+round(low*3) if active else 1
        brick = c["brick"]*(.24+.43*go)
        row[:amount] = brick
        if upper and p<.96:
            row[shift:shift+2] = c["lemon"]*(.8-.42*p)
        elif not upper and k<1.15:
            row[shift:shift+2] = c["eye"]*(.45+.4*go)
        if big and active:
            row[5:7] = c["cherry"]*.41
    if e.beat:
        v["t"] = round(v["t"])
    age = int(2*v["t"])%16
    # Threats have definite gaps and advance a cell at a time.
    for j in (0,1):
        pos = (age+8*j)%16
        y = 8-min(8,pos)
        if big and p<1 and j==side:
            y = min(8,y+int(11*p))
        base = 8+y if j else -y
        sign = 1 if j else -1
        size = 1+round(2*low)+(pos<6)
        for m in range(size):
            face[(base+sign*m)%32] = c["brick"]*(.34+.24*go)
        if y==0 and not big:
            face[(base-2*sign)%32] = c["brick"]*.42
    # Four blue lives on the back wall, lost one pair at a time.
    lives = 1+(3-n//8%4)
    back[::8][:lives] = c["eye"]*(.23+.27*go)
    coin = (16+v["coin"]) if not big else (8+v["height"] if side else 32-v["height"])%32
    if not big:
        # Walk the doorstep, run up a jamb on the kick. Hit a brick and squash.
        step = v["step"] if go>.4 else int(v["t"]*.8)
        x = 8-abs(step%16-8)
        runner = x if leap==0 else (8+leap if x>=4 else -leap)
        crushed = (age%8>=6 and leap==0)
        eaten = s.togo<16
        width = 1+int((eaten and n%2==0) or (not eaten and leap==0))
        if crushed:
            width = 1
        face[np.arange(runner-width,runner+width+1)%32] = c["cherry"]
        face[(runner+width*(1 if x>=4 else -1))%32] = c["eye"]
        # One, four, sixteen. Copies line up to take the hit together.
        count = 16 if s.togo<5 else 4 if eaten or f.pad["clone"].held else 1
        if count>1:
            face[(runner+np.arange(1,count)*(32//count))%32] = c["cherry"]*.78
        if p<.9:
            wall = 16 if side else 24
            fist = int(8*p)
            face[(wall + (1 if side else -1)*np.arange(fist,fist+3))%32] = c["cape"]*(1-p*.6)
    else:
        # Each new note picks the landing tile. A three-square cape follows
        # the direction of travel and a pale fist goes through the obstacle.
        direction = 1 if n//8%2==0 else -1
        if mode==0:
            runner = (8 if side else 0)+(1 if side else -1)*(2+leap+v["height"]//2)
        elif mode==1:
            runner = 4+direction*(v["step"]*4+leap)
        elif mode==2:
            runner = 20+direction*(v["height"]-3+leap)
        else:
            runner = 8*(v["block"]%4)+direction*round(5*low)
        if s.since<3:
            runner = 4+direction*min(16,int(s.since*8))
        amount = 2+round(2*low)+int(s.since<3)
        twins = f.pad["clone"].held or (inverted and n%16<8)
        for copy in range(1+int(twins)):
            a = runner+16*copy
            face[(a-direction*(amount+np.array([2,4,6])))%32] = c["cape"]*f.knob["cape"]
            face[np.arange(a-amount,a+amount+1)%32] = c["cherry"]*(.76+.22*hit)
            face[(a+direction*np.arange(amount-1,amount+1))%32] = c["eye"]
            if p<.78:
                fist = a+direction*(amount+1+int(p*7))
                face[(fist+direction*np.arange(2))%32] = c["punch"]*(1-.74*p)
    if inverted:
        tiles[:32] = np.roll(face,16,axis=0)
    # Put the chiptune in a free space so the eye and cape stay legible.
    where = (coin+16*inverted)%32
    spare = np.flatnonzero((tiles[:32,0]<.47) & (tiles[:32,2]<.48))
    if spare.size:
        where = spare[np.argmin(abs((spare-where+16)%32-16))]
        tiles[where] = c["lemon"]*(.48+.52*hit)
        if hit>.46 and (where+1)%32 in spare:
            tiles[(where+1)%32] = c["punch"]*hit
    np.take(tiles,v["tile"],axis=0,out=rgb)
    rgb *= v["ink"]
    rgb *= s.light*(.17+.83*np.clip(s.togo/8,0,1))*min(1.,.22+3*f.energy)
    for key in ("t","kick","punch","note"):
        v[key] += b
