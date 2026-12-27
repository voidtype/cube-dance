"""Timewarp. Twenty-four time zones step round the roof of a folded map.
A scarlet date line zigzags down the front. The synth throws a white courier
along it, a kick splits midnight and the snare sends dawn up the other side.
At a crossing yesterday plays beside today. A bar of live light is printed
again on the facing post, backwards on the second drop, double speed on the third."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Timewarp", "artist": "Sub Focus", "bpm": 174.0, "seconds": 277}
SWATCHES = {"line": "#ff0026", "noon": "#e0faff", "dawn": "#9431ff",
            "night": "#1a22a4", "day": "#238bff"}
KNOBS = {"longitude": Knob(0.,-6.,6.), "warp": Knob(1.,.35,1.8)}
PADS = {"yesterday": Pad("fire","dawn"), "change side": Pad("toggle","line")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Equal distances round the horizontal square, zero at the front.
    across = np.abs(z)>=np.abs(x)
    q = np.where(across,np.where(z>0,x,4-x),np.where(x>0,2-z,6+z))
    i = np.flatnonzero(cube.rails)
    j = np.flatnonzero(cube.posts | cube.corners)
    # Work on each bank separately. No LED in a bank needs the other
    # bank's pitch, envelope or border calculation.
    banks = []
    for positive in (False,True):
        bank = j[(x[j]>0)==positive]
        banks.append((bank,y[bank],z[bank]>0,np.abs(x[bank])>np.abs(z[bank]),
                      cube.corners[bank],cube.diagonals[bank]))
    return dict(score=Score(), hero=Hero("lead",312,575), rails=i, banks=banks,
                hour=q[i]*3, roof=y[i]>0, front=z[i]>.72, delta=np.abs(q[i]*3-8*np.rint(q[i]*3/8)),
                tape=np.zeros((2,32,6),np.float32), slot=-1, start=0, days=0,
                k=9., sn=9., note=9., pitch=.45, hand=1, clock=0., tick=0., shift=0.,
                rewind=99., bass=0., bend=0., time=0., turn=1)


def band(d,r):
    return np.clip(.5+(r-np.abs(d))*38,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",312,575), slot=-1, start=0, days=0, k=9.,
                 sn=9., note=9., hand=1, pitch=.45, rewind=99., clock=0., tick=0.,
                 shift=0., bass=0., bend=0., time=0., turn=1)
        v["tape"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, days=s.drops)
        if f.track and f.track.phrase:
            v["days"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                            for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    mirror, fold, scene = n//8%2,n//16%2,s.scene%4
    day = v["days"]
    burst = max(0.,min(1.,(11-s.since)/3))
    drive = max(s.drive,burst)
    v["time"] += dt
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    v["sn"] = 0. if e.snap else v["sn"]+dt
    v["note"] += dt
    if e.snap:
        v["turn"] *= -1
    # A change of pitch within a sustained bend also gets a new courier.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.22) or s.drop:
        v.update(pitch=h.pitch, hand=-v["hand"], note=0.)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.10))
    v["bend"] += (h.pitch-v["bend"])*(1-np.exp(-dt/.22))
    v["rewind"] += dt
    if e.beat or s.drop:
        v["clock"] = 0.
        if n%4==0:
            v["tick"] += 1 if not fold else -1
            if day and drive>.42 and (n%8==0 or s.storm>.54):
                v["rewind"] = 0.
    else:
        v["clock"] += dt
    if s.drop or f.pad["yesterday"].pressed:
        v["rewind"] = 0.
    v["shift"] += (v["tick"]-v["shift"])*(1-np.exp(-dt/.12))
    k,snap = v["k"],v["sn"]
    low = v["bass"]
    pitch = .64*v["pitch"]+.36*v["bend"]
    bright = max(h.level,np.exp(-v["note"]/.44))
    # Store eight samples per beat, filling any gaps between frames.
    # The new bar always starts on the crossing, even after a cue.
    tape = v["tape"]
    phase = (n%4+min(.999,v["clock"])) if getattr(f.audio,"beat_confidence",0.)>.4 else v["time"]%4
    slot = int(phase*8)
    live = (min(k,2.),min(snap,2.),low,pitch,bright,v["hand"])
    if slot<v["slot"]:
        tape[1] = tape[0]
        v["slot"] = -1
    tape[0,max(0,min(slot,v["slot"]+1)):slot+1] = live
    v["slot"] = slot
    at = 31-slot if day==2 else (slot*2)%32 if day>=3 else slot
    old = tape[1,at]
    crossing = v["rewind"]
    echo = min(1.,max(0.,(4.2-crossing)*3))
    # Noon and night on opposite sides. The border between them jumps
    # a whole sector while time runs backwards under the messenger.
    offset = v["shift"]+f.knob["longitude"]-echo*(1-min(1.,crossing*.55))*4
    hour = v["hour"]
    zone = hour-offset
    centre = np.rint(zone)
    sun = (.5+.5*np.cos(centre*np.pi/12))**2
    gap = np.abs(zone-centre)
    top,front = v["roof"],v["front"]
    width = .10+.094*low+.034*burst
    strips = (gap<width)*top*np.where(front,1.,.36*drive+.09*burst).astype(np.float32)
    sky = c["night"]*(strips*(1-sun))[:,None]+c["day"]*(strips*sun)[:,None]
    sky += c["noon"]*(strips*(sun>.89)*(.45+.41*e.air))[:,None]
    # The snare folds dawn round a roof corner. Hats cut across the
    # dark spaces. At ground level the kick splits the midnight mark.
    delta = v["delta"]
    sunrise = band(delta-4.8*snap,.72)*max(0.,1-snap)*top*np.where(front,1.,.28*burst)
    sky += c["dawn"]*(sunrise*(.32+.75*drive))[:,None]
    sky += c["noon"]*((gap>.41)*top*front*e.air*.69)[:,None]
    floor = ~top*np.where(front,1.,.39*drive+.1*burst).astype(np.float32)
    split = band(delta-.1-5.2*k,.65+.27*low)*max(0.,1-k)
    shadow = (gap<.07+.085*low)*(delta<1.4+2.6*low)
    sky += c["dawn"]*(floor*(split+shadow*(.35+.55*low)))[:,None]
    sky += c["line"]*(floor*band(delta,.42+.68*e.thump))[:,None]
    rgb[v["rails"]] = sky
    # One stripe changes lanes at the equator, then changes back.
    # Live and replayed events are given opposite sides of the map.
    right = bool(mirror) ^ f.pad["change side"].active
    for bank,events,now in ((right,live,True),(not right,old if echo else live,False)):
        j,y,front,lane,corner,lace = v["banks"][int(bank)]
        if now:
            switch = (y>.22-.31*low) | (y<-.38-.24*low)
            red = ((lane==switch) & ~corner | (np.abs(y+.09)<.085+.12*low) | lace) & front
            posts = c["line"]*(red[:,None]*np.float32(.58+.42*low))
        else:
            posts = np.zeros((len(j),3),np.float32)
        kick,sn,bass,tone,shine,direction = events
        u = y if now else -y
        if scene==2:
            u = np.abs(y)*2-1
        height = direction*(1.49*tone-.69)
        # Each new note sweeps through the border, settling at its pitch.
        if now:
            height -= direction*.42*np.exp(-v["note"]/.21)
        if not now and not echo:
            height = -.47+.91*bass
        # A long blue tongue of bass overshoots the line on the kick.
        wake = band(u-height+.25*direction,.12+.19*bass)
        hit = band(u+1-2.88*kick,.32)*max(0.,1-kick)
        cut = band(u*v["turn"]-1+2.73*sn,.19)*max(0.,1-sn)
        power = np.where(front,1.,.24*burst).astype(np.float32)
        if now:
            power[red] = .17
        posts += c["day"]*(power*(wake*(.19+.68*drive)+hit*drive))[:,None]
        posts += c["dawn"]*(power*cut*(.52+.62*drive))[:,None]
        # The courier snaps through midnight and draws the old day's
        # reading in violet on the second post.
        if echo:
            height += .72*np.sin(np.pi*crossing*f.knob["warp"])*direction
            height = float(np.clip(height,-.86,.86))
        if now or echo:
            dot = band(u-height,.095+.087*shine)*front
            surround = band(u-height,.162+.095*shine)*front
            posts *= (1-.96*surround)[:,None]
            posts += (c["noon"] if now else c["dawn"])*(dot*(.55+.63*shine))[:,None]
        rgb[j] = posts
    rgb *= min(1.,f.energy*3.4)*s.light*(.13+.87*min(1.,max(0.,s.togo/8)))*(.86+.18*burst)
