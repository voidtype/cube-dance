"""A knife sticks in the front post, its two edges trembling out of step.
The high tone picks out the blade by pitch. A snare sticks another blade
higher up and the kick throws a pair underfoot. The bass shakes their blue
reflections loose. Eight knives land together on the drop, tracing the mint
outline of an escape artist. On the return they turn point inwards in pairs."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shiver - Original Mix", "artist": "Moleman", "bpm": 169.98, "seconds": 306}
SWATCHES = {"steel": "#83bcff", "frost": "#e0ffff", "mint": "#00ffad", "blue": "#0635c9"}
KNOBS = {"wobble": Knob(1., 0., 1.8), "length": Knob(1., .55, 1.35)}
PADS = {"throw": Pad("fire", "steel"), "outline": Pad("hold", "mint")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    # Two opposing blades per front edge. Split the strips across the
    # width of the truss so the hilt can move while the tip stays buried.
    i = np.flatnonzero(cube.edges & (z>0) & (cube.posts | (abs(z)>abs(x))))
    u = np.where(cube.posts, y, x)[i]
    side = np.where(cube.posts, (x>0).astype(int), 2+(y>0).astype(int))[i]
    slot = side*2+(u>0)
    lane = np.where(z[i]>.915, 1., -1.).astype(np.float32)
    j = np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    trim = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(), hero=Hero("lead", 298, 565), front=i, lane=lane,
                slot=slot, pos=abs(u), side=side, depth=j, z=z[j], top=y[j]>0,
                rim=trim, diag=cube.diagonals[trim], high=y[trim]>0,
                age=np.full(8, 90., np.float32), hot=np.zeros(8, np.float32),
                ring=0., low=0., kick=9., snap=9., note=9., pitch=.5,
                count=0, aim=0, start=0, time=0., volley=99., inward=False)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v["age"][:] = 90.
        v["hot"][:] = 0.
        v.update(hero=Hero("lead", 298, 565), kick=9., snap=9., note=9.,
                 start=0, count=0, ring=0., low=0., volley=99., inward=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["note"] += dt
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.15))
    v["age"] += dt
    v["hot"] *= np.exp(-dt/.95)
    if s.drop:
        v.update(start=e.beats, inward=s.drops%2==0)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["inward"] = any(p.kind=="chorus" and p.time<f.track.elapsed-32*s.span
                              for p in f.track.phrases)
    n = e.beats-v["start"]
    v["volley"] = 0. if s.drop or f.pad["throw"].pressed else v["volley"]+dt
    shot = v["volley"]
    bloom = min(1., max(0., (12-shot)/3))
    intro = bool(f.track and f.track.phrase and f.track.phrase.kind=="intro")
    sparse = (intro or (not s.drops and s.opened<12)) and not bloom
    go = max(bloom, s.drive*(.45 if sparse else 1.))
    bass = float(v["low"])
    ring = max(bloom, float(f.pad["outline"].held), .59*max(0.,(s.storm-.52)/.48))
    v["ring"] += (ring-v["ring"])*(1-np.exp(-dt/(.19 if ring>v["ring"] else 1.4)))
    flip = n//8%2
    # Alternate throws above and below the hands. A held note keeps
    # its knife singing even after the others have come to rest.
    age, hot = v["age"], v["hot"]
    if e.kick and go>.28:
        age[4:6] = 0.
        age[flip*2] = 0.
    if e.snap and (s.opened>4 or v["count"]):
        age[1+2*(v["count"]%2)] = 0.
        if go>.42:
            age[6:8] = 0.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.32):
        v.update(count=v["count"]+1, note=0., pitch=h.pitch)
        side = v["count"]%2 if not sparse or n>=16 else 0
        aim = side*2+int(h.pitch>.40)
        v["aim"] = aim
        age[aim], hot[aim] = 0., 1.
        if go>.65 and n//16%2:
            age[aim^3] = 0.
    if s.drop or f.pad["throw"].pressed:
        age[:] = 0.
    if h.on:
        hot[v["aim"]] = max(hot[v["aim"]], h.level*.84)
    # Damped oscillation at the free end. Opposite ends of the truss
    # show the leading and trailing edges of the same vibrating knife.
    i, slot, u, lane = v["front"], v["slot"], v["pos"], v["lane"]
    a, voice = age[slot], hot[slot]
    tremor = np.exp(-a*.96)*np.sin(12*a+5*np.log1p(a))
    reach = (.207+.035*go+.078*bloom)*f.knob["length"]
    reversed_ = v["inward"] ^ bool(s.scene%2)
    direction = -1 if reversed_ else 1
    if n//16%2:
        direction = np.where(v["side"]%2, -direction, direction).astype(np.float32)
    centre = .42+.14*np.sin(v["time"]*.57+v["side"].astype(np.float32)*1.57)
    drift = .26*np.clip(1-a*4,0,1)
    q = (u-centre)*direction + drift
    q += (lane*.185*tremor*f.knob["wobble"])*np.clip(.5+q*2,0,1)
    r = q/reach
    engaged = np.maximum(np.clip(1-a/(4+8*go),0,1), voice)
    ready = (v["side"]<2) | (s.opened>5)
    floor = np.where(ready, .53*go, 0.).astype(np.float32)
    lit = np.maximum(engaged, floor)
    lit = np.maximum(lit, bloom)
    if s.calm>5 and not bloom:
        lit = np.maximum(lit, .54*(slot==v["aim"]))
    # Leave the empty slots genuinely dark. A pair above the head
    # trades places with one underfoot. New strikes can break the rule.
    if not bloom:
        pair = (v["side"]==2+flip)
        if sparse:
            waiting = (v["side"]==0) & ((slot==v["aim"]) | (n>=8))
            if n>=16:
                waiting |= (v["side"]==1) & (slot==v["aim"])
            lit = np.where(waiting | (slot==v["aim"]), np.maximum(lit,.7), 0.)
        else:
            waiting = (v["side"]<2) | pair
            if s.scene%3==1:
                waiting = ((slot%2)==flip) | (v["side"]==v["aim"]//2)
            lit *= (waiting | (a<.58) | (voice>.22))
    blade = (r>-.97) & (r<.23) & ((lane>0) | (r>-.64))
    hilt = (r>.43) & (r<1.) & ((lane<0) | (r>.82))
    guard = abs(r-.29)<.105
    edge = (r>-.90) & (r<-.68)
    # In the drop the space between the handles draws a fine green
    # silhouette. Every fourth bar the silhouette breathes in.
    air = (lane>0) & (abs(r)>1.10) & (u<.77-.12*(n//8%2))
    glint = np.clip(1-abs(r+.90-1.24*np.minimum(a*1.45,1))/.22,0,1)
    blue = hilt*lit + blade*(lane<0)*.48*lit
    steel = blade*lit*(.22+.27*engaged+.22*bloom)
    mint = guard*lit + air*(.4+.43*bass)*float(v["ring"])
    frost = (edge*.26 + blade*(glint*.37+voice*.83))*lit
    for ch in range(3):
        rgb[i,ch] = (c["blue"][ch]*blue + c["mint"][ch]*mint +
                     c["steel"][ch]*steel + c["frost"][ch]*frost)
    # Twin sets of blue reflections recoil into the dark. Low hits
    # start at the feet and snares streak back over the head.
    j, z = v["depth"], v["z"]
    recoil = np.where(v["top"], v["snap"], v["kick"]).astype(np.float32)
    speed = 2.7 if s.scene%3 else 1.85
    gap = abs(1-z-speed*recoil)
    echo = np.clip(1-gap/(.35+.35*bass),0,1)
    teeth = (abs(np.sin(5.5*z+v["time"]*1.25)) < .26+.41*bass) & (z>-.46)
    rgb[j] = (echo*(.35+.55*go))[:,None]*c["mint"]
    rgb[j] += (teeth*(.22+.65*bass)*go)[:,None]*c["blue"]
    if sparse:
        rgb[j] *= min(.65, n/32)
    j = v["rim"]
    contact = np.where(v["high"], e.crack, e.thump)
    rgb[j] = (v["diag"]*(.16+.66*contact)*go*((v["high"]==bool(flip)) | (contact>.35)))[:,None]*c["blue"]
    rgb[j[~v["diag"]]] = c["mint"]*(.85*v["ring"])
    if sparse:
        rgb[j] *= .15
    rgb *= min(1., .12+3.6*f.energy)*s.light*min(1.,max(.16,s.togo/8))
