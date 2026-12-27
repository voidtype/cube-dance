"""The Lamborghini at the kerb. A pair of ivory pop-up lamps wink with the clipped guitar,
canted yellow doors behind them. The kick drives blue lane markings under the car and
the snare throws brake lights across the spoiler. It parks in the break, lamps still moving.
Both doors fly up on the first chorus. Next time one vaults over the roof to trade places
with the other, left then right, the black air intakes cut all the way through the yellow."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Welcome To Japan", "artist": "The Strokes", "bpm": 123.99, "seconds": 230}
SWATCHES = {"lemon": "#ffce00", "lamp": "#fff6de", "road": "#114dff", "brake": "#ff1642"}
KNOBS = {"door lift": Knob(1, .25, 1.25), "wheelbase": Knob(1, .6, 1.35)}
PADS = {"scissors": Pad("fire", "lemon"), "high beam": Pad("hold", "lamp")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Half the outline on either side. Zero at the sill, one at the roof hinge.
    front = (z > .72) & (np.minimum(abs(x),abs(y)) < z+.08)
    i = np.flatnonzero(front)
    u = np.where(abs(x)>abs(y), .5+.5*y, np.where(y<0, .5*(abs(x)-1), 1.5-.5*abs(x)))
    road = np.flatnonzero(~front & (y<-.74))
    rear = np.flatnonzero(~front & (y>.74))
    return dict(score=Score(), hero=Hero("lead",303,680), front=i, u=u[i], side=np.sign(x[i]),
                road=road, rear=rear, depth=z[road], lane=x[road],
                spoiler=np.where(abs(z[rear])>abs(x[rear]),abs(x[rear]),2+z[rear]),
                post=np.flatnonzero(cube.posts & (z<0)), y=y, t=0., hit=9., kick=9., snap=9.,
                start=0, note=0, pitch=.35, miles=0., lift=99., gear=0, turn=0.)


def beam(rgb, i, colour, strength):
    j = np.flatnonzero(strength>.005)
    rgb[i[j]] += colour*strength[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",303,680), hit=9., kick=9., snap=9., lift=99., start=0, turn=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v["start"] = e.beats
        v["gear"] = s.drops
        if f.track and f.track.phrase:
            v["gear"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    v["t"] += b
    v["hit"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["hit"]>.26):
        v.update(hit=0., pitch=h.pitch, note=v["note"]+1)
    v["lift"] = 0. if f.pad["scissors"].pressed or s.drop else v["lift"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    n, t = e.beats-v["start"], v["t"]
    act, switch = (s.scene+v["gear"])%3, 1-2*(n//8%2)
    age = v["lift"]
    open_for = max(0.,min(1.,(10-age)/2))
    drive = max(s.drive,open_for)
    bass = min(1.,e.rumble)
    press = min(1.,max(0.,s.togo/8))
    live = min(1.,.17+3*f.energy)
    # Lane dashes accelerate under the tyres. Each kick kicks a solid axle forward.
    v["miles"] += b*(.12+drive*(.46+.56*bass))*(-1 if f.reverse else 1)
    i, z, x = v["road"], v["depth"], v["lane"]
    track = np.where(abs(x)>.75,z,abs(x)-1.75)
    dash = (track*(1.3+.4*(act==2))-v["miles"]+.18*np.sign(x)*switch)%1
    beam(rgb,i,c["road"],(dash<.12+.11*bass)*(abs(x)>.76)*(.08+.56*drive))
    gap = .99+track-2.85*v["kick"]
    beam(rgb,i,c["lamp"],(abs(gap)<.24)*(.12+.29*drive)*max(0.,1-v["kick"]))
    # Bass compresses the springs and pushes out the back wheels.
    i = v["post"]
    suspension = abs(v["y"][i]+.62-.45*bass)
    beam(rgb,i,c["road"],(suspension<.06+.14*bass)*drive*.65)
    i, d = v["rear"], v["spoiler"]
    brake = abs(d-(.36+1.91*min(1.,v["snap"])))
    beam(rgb,i,c["brake"],(brake<.24)*max(0.,1-v["snap"])*(.28+.58*drive))
    beam(rgb,i,c["brake"],(abs(d-.57)<.1+.08*bass)*(.06+.54*drive)*(.5+.5*bass))
    beam(rgb,i,c["lamp"],((d*3)%1<.09)*(d>1.3)*min(.42,e.air*1.3)*drive)
    rgb *= (.31+.69*press)*s.light*live

    # Doors slide from a low crouch to two long upright wings. A slower outer
    # sill stays put, so the gap behind each open door becomes visible.
    i,u,side = v["front"],v["u"],v["side"]
    surge = np.exp(-v["hit"]/.29)
    aim = switch*(.065 if v["note"]%2 else -.065)
    v["turn"] += (aim-v["turn"])*(1-np.exp(-b/.09))
    tilt = side*v["turn"]*(1+drive)
    mid = .04+.19*bass+.08*np.sin(t*.8)+.19*h.level
    if n//16%2:
        mid += .18*drive*side*np.sin(t*1.55)
    if act==2:
        mid += .13*drive*(1+np.sin(t*.82))
    lift = 1-(1-min(1.,age/1.35))**3
    if v["gear"]>=2:
        peak = .65+.46*side*np.cos(age*np.pi/2)
    else:
        peak = .86+.22*np.sin(age*1.63)+.10*side*switch
    centre = mid*(1-open_for)+open_for*(.08+lift*peak)
    centre = np.clip(centre*f.knob["door lift"]+tilt,-.1,1.17)
    length = (.15+.11*drive+.19*open_for+.04*bass)*f.knob["wheelbase"]
    dist = u-centre
    vent = (dist<-.04) & (dist>-.26) & ((dist*13)%1<.46)
    metal = (abs(dist)<length) & ~vent
    sill = (abs(u+.19)<.065+.1*e.thump) & (u>-.43)
    body = (.53+.16*drive+.28*open_for)*(.26+.74*press)*s.light*live
    stripe = abs(u-1.45+.88*min(1.,v["snap"]))
    beam(rgb,i,c["brake"],(stripe<.145)*(~metal)*max(0.,1-1.2*v["snap"])*body)
    beam(rgb,i,c["lemon"],metal*(abs(dist-length*.47)>.11)*body)
    beam(rgb,i,c["road"],sill*(.35+.65*e.thump)*live*s.light)
    # Each pluck flips one lamp up. Both lock on high for the first two beats.
    eye = dist-length*.47-.1*(v["pitch"]-.5)
    hot = max(surge,.64*h.level,float(f.pad["high beam"].held),max(0.,1-age*.5))
    lamp = (abs(eye)<.056+.073*hot) & (abs(eye+.035)>.013)
    gleam = (.55+.45*(side==(-1 if v["note"]%2 else 1))) if age>2 else 1.
    beam(rgb,i,c["lamp"],lamp*(.44+.48*hot*gleam)*live*s.hero_light)
