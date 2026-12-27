"""A matchbox walker passes a rust lamp. A pair of enormous black legs strides
through the light, the bass pulling them out of proportion. A metallic note
puts a cold glint on the walker and its shadow. As the lamp sinks in the build
the shadow reaches over the roof, scoops the walker up on the drop and carries
it overhead. The next time, two hands pull it apart into mirror images."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Long Shadows", "artist": "The Upbeats/Noisia/Goth-Trad/DJ Kentaro",
        "bpm": 173.0, "seconds": 224}
SWATCHES = {"rust": "#e83407", "lamp": "#ff9a24", "edge": "#5932ff", "glint": "#bcfaff"}
KNOBS = {"stride": Knob(1, .4, 1.45), "reach": Knob(1, .65, 1.35)}
PADS = {"snatch": Pad("fire", "glint"), "twins": Pad("toggle", "edge")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Unfold front and back from the centre of the floor to the roof.
    a, b = x / np.maximum(abs(x), abs(y)), y / np.maximum(abs(x), abs(y))
    u = np.where(-b >= abs(a), a, np.where(b >= abs(a), np.sign(a)*4-a, np.sign(a)*(2+b)))
    face = (abs(z) > .78) & (np.abs(z) >= np.minimum(abs(x), abs(y)) - .06)
    return dict(score=Score(), hero=Hero("lead", 333, 1012), x=x, y=y, z=z, u=u,
                front=face & (z>0), face=face, depth=~face, side=np.sign(x),
                 clock=0., stride=0., step=0.,
                kick=9., slap=9., note=9., pitch=.5, grab=99., hand=1, doubled=False,
                walk=0., caught=0., start=0, low=0., finger=1)


def bar(d, width):
    return np.clip((width - np.abs(d))*42+.5, 0, 1)


def paint(rgb, tone, light):
    for channel in range(3):
        rgb[:,channel] += tone[channel]*light


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",333,1012), kick=9., slap=9., note=9., grab=99.,
                 low=0., start=0, walk=0., step=0., stride=0., clock=0., doubled=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["clock"] += dt
    v["grab"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    v["note"] += dt
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.2 and v["note"]>.3):
        v.update(pitch=h.pitch, note=0.)
    if e.snap:
        v["finger"] *= -1
    if e.kick:
        v["step"] += 1
    if s.drop or f.pad["snatch"].pressed:
        number = s.drops
        if f.track and f.track.phrase:
            number = max(number, sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                         for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12*s.span))
        v.update(grab=0., caught=v["walk"], hand=1 if v["walk"]>=0 else -1,
                 doubled=number>0 and number%2==0, start=e.beats)
    t, age = v["clock"], v["grab"]
    twin = (v["doubled"] and s.calm<6) ^ f.pad["twins"].active
    n = e.beats-v["start"]
    act = (n//32)%3
    burst = np.clip((10-age)/2,0,1)
    go = max(s.drive, burst)
    lift = np.clip((16-s.togo)/16,0,1)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.14))
    low = v["low"]
    v["stride"] += (v["step"]-v["stride"])*(1-np.exp(-dt/.23))
    gait = np.sin(np.pi*v["stride"]+.19*t)
    v["walk"] = .77*np.sin(t*.31+.18*gait)*(1-lift)+lift*(.65 if s.drops%2==0 else -.65)
    kick, slap = v["kick"], v["slap"]
    u, face, front, z = v["u"], v["face"], v["front"], v["z"]
    side, d = v["side"], np.abs(u)
    # Two projected legs. A kick plants one heel and lifts the other.
    # The bass distorts their length, the snare bends a knee the other way.
    sway = .36*np.sin(t*.34) if act==1 else .13*np.sin(t*.6)
    reach = (.98+.42*go+.6*low+.62*lift)*f.knob["reach"]
    heel = reach + side*(sway+gait*.61*f.knob["stride"]) + .26*(1-z)
    if n//16%2:
        heel = 3.75-heel
    if act==2:
        heel += .44*np.sin(3*z+1.2*t)
    knee = heel + .48 + .46*e.crack*side*v["finger"]
    dark = np.minimum(np.abs(d-heel)-.16-.19*low, np.abs(d-knee)-.14)
    rim = bar(dark-.045,.055)
    pool = bar(d-heel-.19, .76+.24*go+.23*burst+.09*low)
    far = front + .46*((z<0) & (side==v["finger"]) & (go>.55) & (v["y"]>-.5))
    wall = face*pool*(dark>0)*far
    paint(rgb, c["rust"], wall*(.48+.32*go+.32*burst))
    paint(rgb, c["edge"], face*rim*far*(.65+.35*h.level))
    # Low lamp, a cone of sodium light and two sharp footprints.
    lamp = .18*np.sin(.22*t)
    street = front*bar(u-lamp,.26+.16*low)
    paint(rgb, c["lamp"], street*(.22+.31*low+.32*e.thump))
    paint(rgb, c["lamp"], front*bar(u-lamp,.08-.03*lift)*.95)
    shock = bar(d-(.38+1.9*kick),.27+.19*low)*max(0.,1-kick)
    paint(rgb, c["lamp"], front*shock*(.3+.82*go))
    # Shadow crosses the two side walls, clap throws fingers over the lintel.
    track = z+.52*side*gait+.24*np.sin(t+v["y"]*2)
    feet = v["depth"] & (v["y"]<0)
    paint(rgb, c["rust"], feet*bar(track,.14+.25*low)*(.36+.57*go))
    roof = v["depth"] & (v["y"]>0)
    rake = bar(z+1-2.6*slap,.44)*max(0.,1-slap)
    paint(rgb, c["edge"], roof*rake*(.4+.64*go))
    claw = 3.95-1.96*min(1.,slap)
    paint(rgb, c["edge"], front*bar(d-claw,.28)*max(0.,1-slap)*(.5+.6*go))
    # The hand descends in two beats. Its fingers close around the point,
    # pull it up hard and keep it swinging under the roof.
    hanging = age<8 or (s.drops and s.calm<5 and s.storm>.55 and n//8%2==0)
    if hanging or f.pad["twins"].active:
        origin = abs(v["caught"])
        climb = min(1.,max(0.,(age-2)/3))
        caught = origin+(3.6-origin)*climb*climb*(3-2*climb)
        palm = max(0.,1-age/2)**1.6*(3.83-origin)+caught
        pendulum = max(0.,min(1.,(age-5)/2))*.68*np.sin(1.13*t+low)
        pos = (caught+pendulum)*v["hand"]
        offset = (d if twin else u*v["hand"])-palm-pendulum
        fingers = np.abs(offset)-(.16+.32*min(1.,abs(age-2)))
        rgb[front & (fingers<0)] *= .09
        paint(rgb, c["edge"], front*bar(fingers-.18,.18)*(.75+.35*burst))
        paint(rgb, c["lamp"], roof*bar(z-.35*np.sin(age*2),.41)*burst*.88)
    else:
        pos = v["walk"]
    rgb *= s.light*(1-.75*lift**2)*(1-.24*h.shine)
    # The little walker and the enlarged, pitch-shifted glint opposite.
    shine = max(h.level,np.exp(-v["note"]/.48))
    gap = np.abs((d-abs(pos)) if twin else (u-pos))
    gap = np.minimum(gap,8-gap)
    rgb[front & (gap<.25+.09*shine)] = 0
    paint(rgb, c["glint"], front*bar(gap,.105+.085*shine)*s.hero_light*1.22)
    glint = bar(d-(1.14+2.1*v["pitch"]),.10+.15*shine)
    paint(rgb, c["edge"], front*glint*shine*s.hero_light*(gap>.45))
    rgb *= min(1.,.12+3*f.energy)
