"""A runner steals through a pair of harbour lights. Find it by the hole in the pewter
surf, stationary when the beams cross. The low growl opens the stack in fierce orange
slats, then a broadside stitches the sky. On the return run both stacks catch fire and
the wash splits around the bow in two directions."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Runner", "artist": "Enei", "bpm": 172, "seconds": 140}
SWATCHES = {"surf": "#688699", "beam": "#fffca6", "fire": "#ff4803",
            "tracer": "#ff0917", "foam": "#adf1ff", "coal": "#ff9d14"}


def setup(cube):
    g = Place(cube)
    x,y,z = g.x,g.y,g.z
    # Unfold the harbour wall, with the front centred on zero.
    quay = np.arctan2(x,z)*4/np.pi
    floor = np.flatnonzero(y < -.78)
    sky = np.flatnonzero(y > .78)
    stacks = np.flatnonzero(g.post | (g.corner & (y > 0)))
    bearings = [np.arctan2(1.09+z[floor], 1.09+sign*x[floor]) for sign in (-1,1)]
    return dict(score=Score(), engine=Hero("bass", 74, 255), floor=floor,
                sea=quay[floor], foam=g.grain[floor], sky=sky, air=quay[sky],
                stacks=stacks, height=g.up[stacks], port=x[stacks]<0,
                near=z[stacks]>0, bearings=bearings, t=0., volley=9., blast=9.,
                valve=9., side=False, pitch=.4, guns=False)


def paint(rgb, ids, colour, value):
    for i in range(3):
        rgb[ids,i] += colour[i]*value


def render(f,rgb):
    w,c = f.state,f.colour
    h = w["engine"]
    s = w["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if f.discontinuity:
        w.update(t=0.,volley=9.,blast=9.,valve=9.,side=False,guns=False)
    if s.drop:
        w["t"] = 0.
    w["t"] += dt
    t = w["t"]
    for k in ("volley","blast","valve"):
        w[k] += dt
    if e.kick or s.drop:
        w["blast"] = 0.
    if e.snap or s.drop:
        w["volley"],w["guns"] = 0.,not w["guns"]
    if h.note or s.drop:
        w["side"],w["pitch"],w["valve"] = not w["side"],h.pitch,0.
    go = max(s.drive, .9*s.storm if s.since<12 else 0.)
    if not s.drops and s.opened<32:
        go *= .3+.7*min(1.,e.rumble**2)
    second = s.drops>=2
    flip = (e.beats//8)%2
    turn = (e.beats//16)%2
    scene = s.scene%4
    hit = max(0.,1-s.since/9)
    live = min(1.,3.6*f.energy)
    dim = min(1.,.18+.09*max(0.,s.togo))
    # The boat pauses in the crossfire, then darts through the widening gap.
    sweep = np.cos(t*np.pi/8)
    ship = (.97 if not second else -1.1)*np.sin(t*np.pi/8)**3
    q,lo = w["sea"],w["floor"]
    gap = np.abs(q-ship)
    wave = np.sin(14*q-3*t+.8*np.sin(q*9+t))
    sea = (np.abs(q)<1.85) & (gap>.34) & (wave+w["foam"]>.12)
    paint(rgb,lo,c["surf"],sea*(.68+.21*e.air))
    for j,a in enumerate(w["bearings"]):
        aim = (.96+.49*sweep) if j==0 else (1.03-.45*sweep)
        d = np.abs(a-aim)
        paint(rgb,lo,c["beam"],(d<.079+.045*go)*(.47+.35*(d<.028))*(gap>.31))
    # A kick breaks against both sides of the hull. A second wake turns back in.
    kick = w["blast"]
    if kick<1.45:
        r = gap if not turn else np.abs(q+ship*.5)
        trail = .81+2.45*kick-r
        breaker = (trail>0)*(trail<.7+.35*e.rumble)*(r>.29)
        paint(rgb,lo,c["foam"],breaker*(.37+.43*(trail<.23))*(1-kick/1.5)*go)
    if go>.12:
        tide = (gap>.36)&(gap<.69+e.rumble*.72)
        paint(rgb,lo,c["tracer"],tide*go*(.4+.35*e.thump))
    # Red tracer fire in a line above the ship. The snare reverses the guns.
    q,hi = w["air"],w["sky"]
    age = w["volley"]
    if age<1.55:
        away = q if w["guns"] ^ bool(flip) else -q
        dist = np.abs(q) if second or scene==2 else away+1.06
        behind = .61+2.65*age-dist
        stitch = (behind>0)&(behind<2.3)&((behind%.43)<.275)
        paint(rgb,hi,c["tracer"],stitch*(1.15-.64*age)*go)
        paint(rgb,hi,c["beam"],(np.abs(behind)<.18)*go)
    if go>.14:
        slit = np.abs(np.abs(q)-(.29+.51*e.air))
        paint(rgb,hi,c["beam"],(slit<.15)*e.air*go)
        if hit>0:
            paint(rgb,hi,c["fire"],((np.abs(q+.4*t)%1.0)<.52)*hit*.85)
    # Four pistons drive the stacks. The bass moves their stroke and each
    # fresh growl punches a lemon-hot plug out of the foremost cylinder.
    y,ids = w["height"],w["stacks"]
    left,near = w["port"],w["near"]
    if go<.65:
        # A reflected slit climbs one pier as its twin slides down the other.
        level = .44+.32*np.where(left,sweep,-sweep)
        tilt = y-level
        glint = near & (np.abs(tilt)<.115) & (np.abs(tilt)>.035)
        paint(rgb,ids,c["foam"],glint*(.79-go))
        paint(rgb,ids,c["surf"],near*(tilt<-.17)*(y>.08)*(.57-.7*go))
    main = left==bool(w["side"]^bool(turn))
    both = second or scene==1
    power = np.where(near,1.,.58 if scene!=3 else .28)
    fire = max(0.,1-w["valve"]/.85)
    rise = .32+.35*e.rumble+.13*h.level+.15*fire
    piston = np.where(main,rise,.94-.48*rise if not both else rise-.14)
    if scene==3:
        piston = np.where(main,.36+.5*w["pitch"],rise)
    stripe = ((y+.16*t*(1-2*flip)+.06*(~main))%(.28 if turn else .21))
    open_gate = (stripe<(.15 if turn else .12)+.025*hit)&(y<piston)
    hot = (.42+.46*h.level+.26*hit)*go*power
    paint(rgb,ids,c["fire"],open_gate*hot*np.where(main|both,1.,.58))
    shock = np.abs(y-(.19+.9*kick if not flip else .84-.93*kick))
    paint(rgb,ids,c["tracer"],(shock<.18)*max(0.,1.-kick*.8)*go*power)
    if s.since<8:
        arc = np.abs(y-(.9-.71*(s.since%2)/2))
        paint(rgb,ids,c["beam"],(arc<.135)*power*(.55+.38*hit))
    rgb *= live*s.light*dim*(1+.37*hit)*(1-.17*fire)
    spark = np.abs(y-piston)
    light = (spark<.084+.044*fire)*near*(main|both)
    paint(rgb,ids,c["coal"], light*(.2+.21*go+.55*h.level+.57*fire)*s.hero_light*live)
    paint(rgb,ids,c["beam"], (spark<.063)*near*main*fire*s.hero_light*live)
    # Limit the combined glare when a searchlight crosses a fresh volley.
    np.minimum(rgb,.78,out=rgb)
