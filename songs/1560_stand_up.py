"""People On The Ground. A crane pulls back from one khaki dash to reveal rows
of little bodies. Each phrase Hannah sings tugs a torn red standard further
out over them. At the first drop the rows turn the corners and stand up,
heads like lit matches. On the return another army rises upside down from
the roof. They meet halfway, then the snare tears the standard in two."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "People On The Ground", "artist": "Royalston/Hannah Joy", "bpm": 172.0, "seconds": 233}
SWATCHES = {"khaki": "#b3a34e", "dust": "#d87532", "linen": "#fff3c5",
            "flag": "#f91127", "fold": "#ab0414"}
KNOBS = {"stride": Knob(1, .3, 1.7), "fray": Knob(.5, 0, 1)}
PADS = {"stand": Pad("hold", "khaki"), "salute": Pad("fire", "flag")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Leave the joints hollow. Only the crosses catch the light.
    face = (z>.72) & (~cube.corners | cube.diagonals)
    side = (abs(z)<=.72) & (abs(x)>.74)
    floor = np.flatnonzero((y < 0) & ~cube.posts & (face | side | ((z<-.72)&cube.rails)))
    roof = np.flatnonzero((y > 0) & ~cube.posts & (face | (side & (y> .89))))
    # Unwrap the floor rails through the bottom joints onto the posts.
    # The corner lacing is the elbow, with a little room to turn.
    legs = np.flatnonzero((cube.posts & ((z>0) | (abs(x)>.90))) | (cube.corners & cube.diagonals & (z>0)))
    u = np.where(abs(x) < abs(z), x, z)
    return dict(score=Score(), hero=Hero("voice", 300, 930), floor=floor, roof=roof, legs=legs,
                x=x, y=y, z=z, u=u, diag=cube.diagonals, front=(z>.72),
                seam=(cube.xyz[:,1] > 1.17).astype(np.float32),
                time=0., kick=9., snap=9., step=0., walk=0., pull=0., flag=0.,
                note=9., side=1, pitch=.45, lift=0., salute=9., origin=0, act=0, bass=0.)


def ink(rgb, i, colour, amount):
    j = np.flatnonzero(amount > .008)
    if len(j):
        rgb[i[j]] += colour * amount[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(time=0., kick=9., snap=9., step=0., walk=0., note=9., salute=9.,
                 lift=0., pull=0., flag=0., origin=0, bass=0., hero=Hero("voice",300,930))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    for key in ("time","kick","snap","note","salute"):
        v[key] += dt
    if s.drop:
        v.update(origin=e.beats, step=0., walk=0., lift=0., act=s.drops)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["origin"]
    if e.kick or s.drop:
        v["kick"] = 0.
        v["step"] += f.knob["stride"]*(.5 if n//8%2 else 1.)
    if e.snap or s.drop:
        v["snap"] = 0.
    if f.pad["salute"].pressed:
        v["salute"] = 0.
    if h.note:
        v.update(note=0., pitch=h.pitch, side=-v["side"])
        v["pull"] = min(1., v["pull"]+.26)
    v["pull"] *= np.exp(-dt/3)
    v["flag"] += (v["pull"]-v["flag"])*(1-np.exp(-dt/.18))
    v["walk"] += (v["step"]-v["walk"])*(1-np.exp(-dt/.20))
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-dt/.17))
    bass, k, clap = v["bass"], v["kick"], v["snap"]
    t = v["time"]
    crane = min(1., .04+t/28)
    burst = max(0.,min(1.,(11-s.since)/3))
    drive = max(burst, s.drive)
    standing = bool(s.drops and (drive>.36 or s.calm<5)) or f.pad["stand"].held
    v["lift"] += (float(standing)-v["lift"])*(1-np.exp(-dt/(.45 if standing else 2.4)))
    rise = v["lift"]
    second = v["act"] >= 2 or f.pad["stand"].held
    voice = max(h.level,np.exp(-v["note"]/.46))
    build = min(1., .14+.86*max(0.,s.togo/8))
    alive = min(1.,.12+3*f.energy)
    # A short head and a longer body separated by a black notch. Ranks
    # recede down the side rails. A boot hits the earth and dust runs out.
    i = v["floor"]
    u, z = v["u"][i], v["z"][i]
    front = v["front"][i]
    far = (1-z)*.46 + .32*abs(u)
    revealed = np.clip(1+(1.32*crane-far)*15,0,1)
    pitch = .68-.34*crane+.08*(s.scene%2)
    q = (abs(u)/pitch + v["walk"]*.27*rise + .24) % 1
    body = (q<.30+.10*bass) | ((q>.63)&(q<.74))
    dust = np.clip(1.3-abs(abs(u)-.94+1.65*k)*5.8,0,1)*max(0.,1-k)
    ink(rgb,i,c["khaki"],body*revealed*(.38+.22*drive+.22*bass)*(1-.5*rise)*(.68+.32*front))
    ink(rgb,i,c["dust"],dust*(.38+.7*drive)*revealed)
    ink(rgb,i,c["linen"],(q>.63)*(q<.74)*revealed*(.17+.39*e.thump))
    # The rows bend up the posts. The back rank answers a fraction later.
    i = v["legs"]
    y, x = v["y"][i], v["x"][i]
    front = v["front"][i]
    height = 1+y
    if second and standing:
        height = 1-abs(y)
    elif standing and s.scene%3==2:
        height = 1+y*np.sign(x)
    top = .21+.56*crane*drive+rise*(1.72-.28*(~front))+.30*bass
    if burst:
        top += .32
    if s.togo<16:
        top *= .42+.58*min(1.,s.togo/16)
    scale = (.50,.65,.43)[s.scene%3]
    offset = (x>0)*(.5 if n//16%2 else .0) + (~front)*.38
    p = (height/scale-v["walk"]*.48+offset-.17*np.sin(t*1.5+x*3)*rise)%1
    ranks = np.clip((top-height)*9,0,1)*(.54+.46*front)*crane
    uniform = (p<.21+.14*bass+.055*burst)
    face = (p>.60)&(p<.73+.035*burst)
    ink(rgb,i,c["khaki"],ranks*uniform*(.42+.32*drive+.42*burst))
    ink(rgb,i,c["linen"],ranks*face*(.55+.28*rise+.32*e.thump))
    # The first stride travels all the way up even before the next kick.
    edge = abs(height-min(2.2,s.since*1.3)-.22)
    ink(rgb,i,c["linen"],np.clip(1.4-4*edge,0,1)*burst*float(s.since<1.6))
    ink(rgb,i,c["dust"],(abs(height-1.9*k)<.15)*drive*max(0.,1.25-k))
    # Snare snaps the pennant across the top and whips its ends down.
    whip = min(clap,v["salute"])
    end = abs(1-y-1.8*whip)
    ink(rgb,i,c["flag"],(end<.21)*(.25+.75*front)*max(0.,1.3-whip)*max(drive,float(v["salute"]<1.3)))
    rgb *= s.light*build*(1-.24*h.shine)
    # A hem split between truss chords. Each syllable pulls the bright
    # brass eyelet to a new place along the moving edge.
    i = v["roof"]
    front = v["front"][i]
    a = v["u"][i] * (-1 if (n//16+s.drops)%2 else 1)
    if second and standing:
        a = 2*abs(a)-1
    seam = v["seam"][i]
    tear = f.knob["fray"]*(.36*seam+.18*np.sin(7*a+2.8*t+seam*3))
    reach = .22+.48*v["flag"]+.29*voice+.35*rise+.5*max(0.,1-whip)
    cloth = (1-a+tear<reach*1.27) & (a<.94)
    field = (front+.58*(~front)*rise)*min(1.,.22+crane+.5*voice)
    ink(rgb,i,c["fold"],cloth*field*.68)
    ink(rgb,i,c["flag"],cloth*field*(.46+.42*seam+.38*burst))
    eye = .78-1.54*v["pitch"]
    pin = abs(a-eye-.055*np.sin(2*t))
    ink(rgb,i,c["linen"],(pin<.08+.14*voice)*front*(.34+.85*voice))
    # A sung answer on a front post, even while the field is lying down.
    i = v["legs"]
    badge = abs(y-(v["pitch"]*1.4-.68))
    mark = v["front"][i]*(x*v["side"]>0)*np.clip((.25-badge)*19,0,1)
    ink(rgb,i,c["flag"],mark*(.31+.86*voice))
    ink(rgb,i,c["linen"],mark*(badge<.072)*voice)
    rgb *= s.hero_light*alive*(.42+.58*build)
