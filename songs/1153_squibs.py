"""Spor's firing board. A live wire skips along brass nails below the DJ,
each crack knocking plaster off the corresponding spot overhead. Kicks throw
the current up one side, the bass bends the exposed steel and a snare shears it.
At the drops the operator rakes the board with both hands, first outwards,
then in crossing volleys and finally one continuous rip through both walls."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Machine Gun - Spor Remix", "artist": "Noisia", "bpm": 171.79, "seconds": 326}
SWATCHES = {"wire": "#ff4605", "brass": "#ffb526", "dust": "#ffefd7",
            "steel": "#2864ec", "arc": "#8ddfff"}
KNOBS = {"shrapnel": Knob(1., .3, 1.7), "rake": Knob(1., .4, 1.9)}
PADS = {"volley": Pad("fire", "brass"), "strip": Pad("hold", "steel")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    horizontal = cube.rails & (np.abs(x)<np.abs(z))
    board = np.flatnonzero(horizontal & (y<0) & (z>0))
    roof = np.flatnonzero(horizontal & (y>0))
    sides = np.flatnonzero(cube.posts | cube.corners)
    lines = np.flatnonzero(cube.rails & ~horizontal)
    # Nine nails and the corresponding breakaway panels. The top row
    # of squibs is wired in reverse at the back.
    def nails(i):
        q = x[i]*5.45
        return np.clip(np.rint(q).astype(int)+4,0,8), np.abs(q-np.rint(q))
    nail,d = nails(board)
    panel,r = nails(roof)
    return dict(score=Score(), hero=Hero("stab",390,1120), board=board, nail=nail, d=d,
                roof=roof, panel=np.where(z[roof]>0,panel,8-panel), r=r, near=z[roof]>0,
                grit=cube.rng.random(len(roof)).astype(np.float32),
                sides=sides, y=y[sides], face=z[sides]>0, right=x[sides]>0,
                diag=cube.diagonals[sides], tilt=(np.abs(x[sides])-np.abs(z[sides])),
                lines=lines, z=z[lines], top=y[lines]>0, rail=x[lines]>0,
                age=np.full(9,12.,np.float32), hand=0, way=1, start=0, drop=0,
                rake=99., shot=9., kick=9., snap=9., arm=False, advance=0., cursor=0.,
                last=-1, bass=0., turn=1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",390,1120), start=0, drop=0, rake=99., shot=9.,
                 kick=9., snap=9., cursor=0., advance=0., hand=0, last=-1, bass=0.)
        v["age"].fill(12.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    flip, double, act = n//8%2,n//16%2,(s.scene+v["drop"])%4
    boom = max(0.,min(1.,(11-s.since)/2))
    go = max(s.drive,boom)
    open_wall = max(boom, float(f.pad["strip"].held), min(1.,s.storm*go))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["turn"] *= -1
    if e.kick:
        v["arm"] = not v["arm"]
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.14))
    bass = v["bass"]
    v["age"] += dt
    v["shot"] += dt
    v["rake"] += dt*f.knob["rake"]
    if s.drop or f.pad["volley"].pressed:
        v.update(rake=0., last=-1)
    # A falling transient can re-arm the contact between two rapid stabs.
    if h.note or (e.snap and v["shot"]>.19):
        step = 1+int(h.pitch>.54)+double
        if not 0<=v["hand"]+v["way"]*step<=8:
            v["way"] *= -1
        v["hand"] += v["way"]*step
        v["shot"] = 0.
        v["age"][v["hand"]] = 0.
        if open_wall>.55 and flip:
            v["age"][8-v["hand"]] = .08
        v["advance"] += (.18+.31*bass)*v["turn"]
    rake = v["rake"]
    if rake<8:
        tick = int(rake*6)
        if tick!=v["last"]:
            v["last"] = tick
            j = abs(tick%16-8)
            if v["drop"]%2==0:
                j = abs((tick+4)%16-8)
            v["age"][[j,8-j]] = 0.
            if v["drop"]>=4:
                v["age"][(j+3)%9] = .08
    v["cursor"] += (v["advance"]-v["cursor"])*(1-np.exp(-dt/.13))
    # The cable forks at the kick. The two lengths of bare wire part
    # from the contact point, peeling away towards the two bottom corners.
    k,snap = v["kick"],v["snap"]
    d,j = v["d"],v["nail"]
    age = v["age"][j]
    hit = np.exp(-age/.46)
    contact = np.abs(j-v["hand"])
    fork = (np.abs(contact-8*k)<1.3)*max(0.,1-k)
    plate = (d<.18+.09*bass)*(.31+.42*hit+.13*go)
    board = c["brass"]*plate[:,None]+c["wire"]*(fork+.45*(contact==0))[:,None]
    # Cut a black notch on either side of the live contact.
    board *= np.where((contact==1) & (hit<.28), .06, 1.)[:,None]
    board += c["dust"]*((d<.46)*hit)[:,None]
    rgb[v["board"]] = board*s.hero_light
    # Dust blooms from individual contacts with a short delay, then
    # crumbles into the unlit gaps, exposing a row of cold lamps.
    age = v["age"][v["panel"]]
    r = v["r"]
    dust = np.clip((age-.04)*9,0,1)*np.clip(1.4-age*1.27,0,1)
    chips = (v["grit"]<dust*f.knob["shrapnel"])*(r<.18+.64*age)
    face = np.where(v["near"],1.,.34)
    lamp = (r<.29)*(age>.47)*(age<2.8)*open_wall
    steel = lamp*(.48+.41*bass)
    roof = c["steel"]*steel[:,None]+c["dust"]*(chips*dust*.83)[:,None]
    # A whole block lifts before breaking into grains. Leave the copper
    # undercoat showing briefly so isolated stabs also read at a distance.
    plug = (r<.43)*(age<.32)
    roof += c["dust"]*(plug*.68)[:,None]
    roof += c["wire"]*((r<.27)*np.exp(-age/.67))[:,None]
    rgb[v["roof"]] = roof*face[:,None]
    # Each side of the plaster wall shears in a different direction.
    # The bass prises open the slats. The snare tears one long white seam.
    y,right = v["y"],v["right"]
    side = np.where(right,1.,-1.)
    front = v["face"]
    u = y*side if act in (1,3) else y
    if double:
        u = np.abs(u)-.4
    tilt = v["tilt"]*1.65
    phase = u*(1.68+.44*flip)+tilt+v["cursor"]+.43*bass*side
    slat = np.abs(phase-np.rint(phase))
    steel = (slat<.073+.114*bass+.043*open_wall)*(.34+.44*go+.30*open_wall)
    steel *= front | ((right==v["arm"]) & (open_wall>.43))
    ignition = (1+y)-2.8*k
    if act==3:
        ignition = 1-y-2.8*k
    wire = np.clip(1.2-np.abs(ignition)/.49,0,1)*np.where(right==v["arm"],1.,.33+.55*open_wall)
    rip = (u*v["turn"]+1)-2.77*snap+tilt*.45
    seam = np.clip(1.5-np.abs(rip)/.20,0,1)*max(0.,1-snap)
    # The first pull tears two long strips out of the plaster. Drop
    # three peels one upwards and one downwards.
    if rake<2.4:
        pull = y*side if v["drop"]==3 else y
        behind = 1.53*rake-1.-pull
        steel = np.where(front & (behind>0) & (behind<1.06), 1., steel)
        seam = np.maximum(seam, (np.abs(behind)<.16)*.9*front)
    side_rgb = c["steel"]*steel[:,None]+c["wire"]*(wire*(.46+.66*go))[:,None]
    side_rgb += c["arc"]*(seam*(.61+.27*go))[:,None]
    side_rgb += c["brass"]*(v["diag"]*(right==v["arm"])*(.3+.56*e.thump))[:,None]
    rgb[v["sides"]] = side_rgb*np.where(front,1.,.17)[:,None]
    # The firing leads vanish into the depth of the stage.
    z = v["z"]
    q = np.where(v["top"],snap,k)
    travel = np.abs(z-1+q*3.1)
    send = (travel<.31+.16*boom)*(v["rail"]==v["arm"] if not double else 1)
    rgb[v["lines"]] = c["wire"]*(send*(.43+.54*go))[:,None]
    rgb *= s.light*(.10+.90*min(1.,max(0.,s.togo/8)))*min(1.,3.6*f.energy)*(.84+.21*boom)
