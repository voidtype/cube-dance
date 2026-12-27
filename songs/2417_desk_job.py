"""Flat Beat. A single shaggy yellow sleeve droops over a steel desk. Every
bass attack drops a fat mitten on the desk with a delayed elbow bounce.
A pink phone rattles in the other hand on claps. The desk tips end up at the
drop, carrying the arm with it. Next time it tips the other way and both
hands get involved. In the breaks the phone dangles by its curly cord."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Flat Beat", "artist": "Mr. Oizo", "bpm": 129.04, "seconds": 325}
SWATCHES = {"felt": "#ffc900", "fur": "#fff789", "steel": "#8890a2",
            "phone": "#ff1373", "ring": "#ffb8da"}
KNOBS = {"flop": Knob(1., .3, 1.3), "tilt": Knob(1., 0., 1.25)}
PADS = {"slap": Pad("fire", "felt"), "ring": Pad("hold", "phone")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    # One continuous coordinate down the left post, over the desk and
    # up the right post, with some extra sleeve over the top at each end.
    u = np.where(-y>abs(x), x, np.sign(x)*(2+y))
    u = np.where(y>abs(x), np.sign(x)*(4-abs(x)), u)
    face = np.flatnonzero(z>.77)
    ends = np.flatnonzero(cube.rails & (np.abs(z)<.75))
    return dict(score=Score(), hero=Hero("bass", 43, 194), face=face, u=u[face],
                fuzz=cube.rng.random(len(face)).astype(np.float32),
                ends=ends, z=z[ends], top=y[ends]>0, right=x[ends]>0,
                slap=9., kick=9., phone=9., clock=0., nod=0., index=0,
                tilt=0., begin=0, rumble=0., flex=0., change=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",43,194), slap=9., kick=9., phone=9., clock=0.,
                 nod=0., index=0, tilt=0., begin=0, rumble=0., flex=0., change=0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(begin=e.beats, clock=0.)
    v["clock"] += b
    v["slap"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["phone"] = 0. if e.snap else v["phone"]+b
    if h.note or f.pad["slap"].pressed or s.drop or (h.on and abs(h.pitch-v["change"])>.2 and v["slap"]>.27):
        v.update(slap=0., index=v["index"]+1, change=h.pitch)
    t, n = v["clock"], e.beats-v["begin"]
    k, age = v["kick"], v["slap"]
    loud = min(1., 2.7*f.energy)
    slam = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,slam)
    v["rumble"] += (e.rumble-v["rumble"])*(1-np.exp(-b/.13))
    low = v["rumble"]
    swap = (-1 if (s.scene//2+s.drops)%2 else 1)
    # Desk tips from a pivot on the floor. The upturned end stays under the
    # hand. The opposite end skids along the rail to make room.
    tilt = (.85+.34*np.cos(np.pi*t/2)) if s.drops%2 else (1.04-.59*np.cos(np.pi*t))
    if s.drops >= 3:
        tilt = 1.4*abs(np.cos(np.pi*t/3))**3
    goal = max(slam, .69*s.storm*(n//8%2))*tilt*f.knob["tilt"]
    v["tilt"] += (goal-v["tilt"])*(1-np.exp(-b/(.11 if s.since<1 else .28)))
    up = min(1.48,v["tilt"])
    u = v["u"]*swap
    desk = 1+up
    # A slap lands at once. Wrist, elbow then shoulder follow with
    # successively longer delays. A held bass note pins the cuff down.
    push = max(np.exp(-age/.23),.72*h.level)
    v["nod"] += (push-v["nod"])*(1-np.exp(-b/.17))
    v["flex"] += (v["nod"]-v["flex"])*(1-np.exp(-b/.28))
    reach = .85+.21*np.sin(t*1.57)+.14*(v["index"]%3)
    bounce = .25*np.sin(10*age)*np.exp(-age*2)
    palm = desk+.14+min(2.65-desk, max(0.,reach*(1-push)+bounce)*f.knob["flop"])
    elbow = 2.87-.8*v["nod"]+.26*np.sin(.78*t)+.28*up
    shoulder = 3.37-.42*v["flex"]+.16*np.sin(t*.72)
    # Three tufts, separated by dark creases. Long fibres at the outline.
    hair = .10*(v["fuzz"]-.5)+.036*np.sin(13*u+5*t)
    mitten = np.abs(u-palm)-hair
    cuff = np.abs(u-elbow)-hair
    sleeve = np.abs(u-shoulder)-hair
    fur = (mitten<.19+.17*push+.09*slam)
    arm = ((cuff<.20+.17*low) | (sleeve<.3+.21*go)) & (u>palm+.35)
    if n//16%2:
        arm |= (u>palm+.42)&(u<elbow-.28)&(v["fuzz"]>.55)
    arm &= (u-palm>.53+.08*push)
    # Brushed steel top, with a black handle cut out. Kick punches a drawer
    # towards the audience. A slap sends the dent running along its edge.
    surface = (u<desk)&(u>-1+.62*up)
    dent = abs(u-desk+min(4.,age*3.7))
    drawer = abs(u-.34*up)<.14+.61*np.exp(-k/.32)
    steel = surface*(.26+.15*go+.29*slam+.46*drawer+.45*(dent<.24))
    steel *= np.where(abs(u-.34*up)<.073,.08,1.)
    # A curled cable, pink mouthpiece and earpiece. It jumps off the hook
    # on each clap and in a second drop becomes another striking hand.
    ring = max(np.exp(-v["phone"]/.5),float(f.pad["ring"].held))
    double = s.drops>0 and s.drops%2==0 and s.storm>.55
    lift = .6*np.sin(min(1.,v["phone"]*1.62)*np.pi)+.19*np.sin(t*6.28)*ring
    phone = 2.09+.24*np.sin(t*.78)+lift
    if double:
        phone = 1.52+.76*(1-push)+lift*.52
    q = -u-phone
    cap = abs(abs(q)-.34)<.122+.055*ring
    cord = (-u<phone-.47)&(-u>1.02)&(np.sin(u*24+4*t)>.13)
    holder = (q>.56)&(q<1.02+.41*low+hair)
    taking_call = min(1.,max(0.,(t-12)/9)) if not s.drops else 1.
    if n//8%2:
        holder |= (q>1.14)&(q<1.46+hair)
    holder &= (q>.68) & (taking_call>.5)
    cord &= (taking_call>.35)
    build = .23+.77*min(1.,max(0.,s.togo/8))
    stage = s.light*build
    main = c["steel"]*(steel*stage)[:,None]
    main += c["phone"]*((cap*(.78+.25*ring)+(abs(q)<.19)*.17+cord*.39)*stage*(.22+.78*taking_call))[:,None]
    main += c["ring"]*((abs(abs(q)-.54)<.07)*ring*stage)[:,None]
    main += c["felt"]*((holder*(.47+.49*go)+arm*(.57+.26*go+.15*slam))*(.63+.37*v["fuzz"])*stage)[:,None]
    # On impact the fingertips splay along the tabletop in three short bars.
    fingers = desk-u
    contact = (fingers>0)&(fingers<.94)&(np.cos(20*fingers)>.03)
    main[contact] *= 1-.91*push
    main += c["felt"]*(contact*push*1.12*s.hero_light)[:,None]
    main[fur] = c["felt"]*((.72+.36*push)*s.hero_light*(.52+.48*build))
    main += c["fur"]*((mitten<.086+.074*push)*(.32+.82*push)*s.hero_light)[:,None]
    rgb[v["face"]] = main
    # Depth rails carry the drawer runners below and the coiled lead above.
    z, top = v["z"], v["top"]
    foot = np.abs(z-.65+min(2.,k*2.9))
    slide = (~top)*((foot<.33)*.89+(abs(z+.38-.6*low)<.18)*.51)
    coil = top & ((v["right"]==(swap<0)) | (slam>.2))
    loop = np.cos(14*z+3.14*t)>.21-.46*ring
    rgb[v["ends"]] = (c["steel"]*slide[:,None]+c["phone"]*(coil*loop*(.36+.52*ring+.25*e.air)*taking_call)[:,None])*stage*(.21+.79*go)
    rgb *= .14+.86*loud
