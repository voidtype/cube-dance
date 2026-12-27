"""Welding the master link. Blue steel hangs in two lengths over the crowd, the
singers picking out its polished edges. The exposed bass plays a pair of orange
links like stops on a fretboard. They draw the two ends down to the anvil.
The kick welds them into an endless chain. Hot scale flies down the side beams,
the snare jerks the top run back and each bass bite drags the weld round a corner.
The return welds from above and below at once. The last one turns the steel to fire.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Chain Emperor Bootleg", "artist": "Fleetwood Mac", "bpm": 172, "seconds": 353}
SWATCHES = {"steel": "#1265ff", "edge": "#58d6ff", "heat": "#ff4206",
            "scale": "#ff931c", "weld": "#fff1c2"}
KNOBS = {"Link size": Knob(1., .58, 1.42), "Haul": Knob(1., .15, 2.1)}
PADS = {"Weld": Pad("fire", "weld"), "Backwind": Pad("toggle", "steel")}


def setup(cube):
    x, y, z = (cube.xyz / 1.15).astype(np.float32).T
    # One turn is four beams. Split the square at the anvil, centre bottom.
    post = cube.posts | (cube.corners & (abs(y) < abs(x)))
    side = cube.rails & (abs(x) > abs(z))
    u = np.where(post, np.sign(x)*(1+y*.5),
                 np.where(y < 0, x*.5, np.sign(x)*2-x*.5))
    rim = np.where(post, abs(x), abs(y)) > 1
    i = np.flatnonzero(~side & (z>0))
    face = (i, u[i], abs(u[i]), rim[i], cube.diagonals[i], y[i], np.sign(u[i]))
    i = np.flatnonzero(side)
    return dict(face=face, rails=(i, .5-z[i]*.5, y[i]>0, x[i]>0),
                score=Score(fade=False), voice=Hero("voice", 300, 820), bass=Hero("bass", 33, 155),
                window=np.hanning(192), spectrum=np.zeros(112), grain=cube.rng.random(len(i)).astype(np.float32),
                time=0., roll=0., tug=0., kick=9., snap=9., hit=9., weight=0.,
                note=9., pitch=.35, last=.35, accent=9., turn=1, segment=None)


def section(track):
    # The opening half has the same music as the return but no chorus flags.
    # Follow the double Down and the following Up in either half.
    if not track or not track.phrase or not track.bpm:
        return None
    phrases = track.phrases
    k = phrases.index(track.phrase)
    kind = [p.kind for p in phrases]
    cues = [j+3 for j in range(len(kind)-3) if kind[j:j+3] == ['down','down','up']]
    cues += [j for j in range(1,len(kind)) if kind[j]=='chorus' and kind[j-1]!='chorus' and j not in cues]
    cues.sort()
    if len(cues) < 2:
        return None
    a,b = cues[:2]
    # Both drum breaks come back in full force after a sixteen-bar change.
    marks = sorted(set(cues+[m for m in (a+7,b+6) if m<len(kind)]))
    start = max((m for m in marks if m <= k), default=-1)
    bar = (track.elapsed - phrases[k].time) * track.bpm / 60
    to = min(((phrases[m].time-track.elapsed)*track.bpm/60 for m in marks if m>k), default=99.)
    age = (track.elapsed-phrases[start].time)*track.bpm/60 if start>=0 else 999.
    part = 'iron'
    if k in (a-2,a-1,b-2,b-1):
        part = 'solo'
    elif k in (a-3,b-3):
        part = 'hang'
    elif kind[k]=='intro':
        part = 'open'
    elif k < a or b-5 <= k < b or kind[k]=='outro':
        part = 'song'
    elif k in range(a+3,a+7) or k in range(b+2,b+6):
        part = 'half'
    return part, k, bar, to, age, (1 if k<b-5 else 2 if k<b+6 else 3)


def pluck(f, st, dt, solo):
    # Track the fundamental with support from the octave. A change of fret
    # can have no trough at all in the envelope of a sustained electric bass.
    w = f.audio.wave
    bass = st['bass']
    st['note'] += dt
    p, onset = bass.pitch, bass.note
    if w is not None and len(w)==192:
        spec = np.abs(np.fft.rfft(w.mean(1)*st['window'],2048))[:112]/192
        hist = st['spectrum']
        hist += (spec-hist)*(1-np.exp(-dt/.117))
        lo, hi = (24,55) if solo else (14,39)
        power = hist[lo:hi]+.62*hist[2*lo:2*hi:2]
        pk = int(power.argmax())
        p = min(1., max(0., (pk-2.)/(hi-lo-5)))
        change = abs(p-st['pitch']) > (.125 if solo else .19)
        onset |= change and bass.level > .32 and st['note'] > .31
    if onset and st['note']>.245:
        st.update(last=st['pitch'], pitch=p, note=0.)
        return True
    return False


def band(distance, width):
    return np.clip((width-np.abs(distance))*68+.5,0,1)


def add(rgb, idx, ink, weight):
    lit = np.flatnonzero(weight>.008)
    if lit.size:
        rgb[idx[lit]] += weight[lit,None]*ink


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(voice=Hero("voice",300,820), bass=Hero("bass",33,155), time=0., roll=0.,
                  tug=0., kick=9., snap=9., hit=9., note=9., weight=0., accent=9., segment=None)
        st['spectrum'].fill(0)
    voice, bass = st['voice'], st['bass']
    s = st['score'].follow(f,bass)
    e, dt = s.ear, f.dt/s.span
    voice.hear(f.audio,e,f.dt,s.span)
    st['time'] += dt
    cue = section(f.track)
    if cue:
        part, k, bar, to, age, number = cue
        slam = age < 1. and st['segment'] != k and f.energy>.06
        st['segment'] = k
    else:
        k, bar, to, age, number = s.scene, st['time'], s.togo, s.since, max(1,s.drops)
        part = 'iron' if s.drive>.5 else 'solo' if bass.held>.42 else 'song'
        slam = s.drop
    solo, forged = part=='solo', part=='iron'
    strength = min(1., .18+3.6*f.energy)
    now = age if forged and age<300 else bar
    act, swap = int(now//32)%4, int(now//8)%2
    drive = max(s.drive, .93 if forged else .68 if part=='half' else .0)
    big = max(0.,min(1.,(13-age)/3)) if forged else 0.
    st['weight'] += (max(e.rumble*.78,bass.level)-st['weight'])*(1-np.exp(-dt/.21))
    low = st['weight']
    bite = pluck(f,st,dt,solo)
    if e.snap:
        st['turn'] *= -1
    for name,event in [('kick',e.kick or slam), ('snap',e.snap), ('accent',voice.note),
                       ('hit',slam or f.pad['Weld'].pressed)]:
        st[name] = 0. if event else st[name]+dt
    way = (-1 if f.reverse ^ f.pad['Backwind'].active else 1)*(-1 if int(now//16)%2 else 1)
    if not f.freeze:
        st['tug'] += (.118*bite + .092*e.kick - .052*e.snap)*drive
        pull = st['tug']*(1-np.exp(-dt/.145))
        st['tug'] -= pull
        st['roll'] = (st['roll']+way*f.knob['Haul']*(pull+dt*(.033+.21*drive*forged)))%4
    roll, hit, kick, snap = st['roll'], st['hit'], st['kick'], st['snap']
    pitch, note = st['pitch'], st['note']
    spark = np.exp(-note/.42)
    size = f.knob['Link size']
    fade = .13+.87*min(1.,max(0., to/8))**1.4
    hammer = max(0.,1-kick/1.04)
    slap = max(0.,1-snap/.94)
    turn = st['turn']
    idx,u,d,outer,cross,y,sign = st["face"]
    # The bottom seam is the origin of the first circuit. On the return
    # the two halves pull in opposite directions, then fold at the posts.
    if forged:
        axis = u if number==1 else d if number==2 else 2-d
        if act==1:
            axis = np.where(y>0, -u, u)
        elif act==2:
            axis = abs(d-1.)
        v = axis-roll
        repeat = 2. if number==1 or act==2 else 1.
        gap = abs(v-np.rint(v/repeat)*repeat)
        heat = band(gap,.084+.092*low+.05*big)
        reach = 1.
    else:
        sway = .095*np.sin(.76*st['time']+sign*1.23)
        v = d+.048*sign+sway+.10*hammer
        if part=='half':
            v = np.abs(u+.3*turn)-roll
        gap = abs(d-(.58+.84*pitch))
        heat = band(gap,.088+.087*low)
        end = .23-.11*low
        if part=='open':
            end = max(.22,1.42-bar/24)+.27*sign*np.sin(.31*bar)
        if part=='hang':
            end = .35+.69*min(1.,bar/32)
        if part=='song' and act%2:
            end = .37+.23*sign*turn
            v = d+.15*sign*np.sin(st['time']*.45)+.06*turn
        reach = np.clip((d-end)*16,0,1)
    freq = (3 if act in (0,3) else 4) if forged else 3
    q = v*freq
    link = np.rint(q)
    r = abs(q-link)
    flat = (link.astype(np.int32)&1)==0
    # Thick shoulders on the broad links, only one long edge on the narrow ones.
    width = (.165+.109*flat.astype(np.float32)+.029*drive+.03*big)*size
    steel = np.clip((width-r)*22,0,1)*reach
    rim = (r>width-.079) | (outer==flat)
    steel *= np.where(cross,.28,1.).astype(np.float32)
    steel *= np.where(flat|rim,1.,.16).astype(np.float32)
    base = .39+.23*drive+.23*big+.14*voice.level
    if solo:
        base = .31
        steel *= (.58+.42*outer)
    if part=='open':
        heat *= reach
    iron = steel*base*(1-.96*heat)
    glint = iron*rim*.35
    fire = heat*(.78+.35*low+.18*spark)*(.53+.47*steel)
    gold = band(gap,.034+.027*spark)*heat*(.33+.33*low)
    if number==3:
        iron,fire = fire,iron
        glint,gold = gold,glint
    if solo:
        fire, gold = 0., 0.
    # Each kick spreads out from the anvil. Each snare pulls the opposite
    # run apart. Replace the colour underneath a blow to preserve its outline.
    tip = 0.
    if hammer and not solo:
        dist = abs(d-(.04+.92*(1-hammer)**.77))
        strike = band(dist,.092+.067*hammer)*hammer**.58
        if part=='open':
            strike *= .68
        iron *= 1-strike
        glint *= 1-strike
        fire = np.maximum(fire,strike*(.39+.68*drive))
        tip = band(dist,.031)*hammer*drive*.62
    if slap and not solo:
        dist = abs(d-(1.53+turn*sign*.66*(1-slap)))
        cut = band(dist,.111)*slap**.68
        fire *= 1-cut
        gold *= 1-cut
        glint = np.maximum(glint,cut*(.42+.54*drive))
        tip = tip+band(dist,.04)*slap*.36
    if not forged and not solo:
        sheen = abs(u-(1.29+.58*voice.pitch)*turn)
        glint = np.maximum(glint,band(sheen,.123)*(.32+.55*voice.level))
        tip = tip+band(sheen,.044)*np.exp(-st['accent']/.54)*.66
    if hit<3.:
        path = d if number==1 else np.minimum(d,2-d) if number==2 else abs(d-1)
        trail = (.15+hit*(1.04 if number==1 else .65)) - path
        seam = band(trail-.12,.21)
        iron *= 1-seam
        glint *= 1-seam
        fire = np.maximum(fire,seam)
        gold = np.maximum(gold,.73*seam)
        tip = tip+band(trail,.066)*.93
    for ch in range(3):
        rgb[idx,ch] = (iron*c['steel'][ch]+glint*c['edge'][ch]+fire*c['heat'][ch]
                       +gold*c['scale'][ch]+tip*c['weld'][ch])
    # Scale spits out along the side beams, hot ends followed by ragged tails.
    i,z,top,right = st['rails']
    flight = np.where(top,snap,kick).astype(np.float32)
    if hit<2.:
        flight = np.minimum(flight, hit*.75)
    lag = flight*(1.12+.27*right)-z
    flake = np.clip(1-abs(lag-.09)/.26,0,1)*(.35+.65*st['grain'])
    speed = (.42+.69*drive)*(.18 if solo else .42 if part=='open' else 1.)
    add(rgb,i,c['scale'],flake*speed*1.45)
    add(rgb,i,c['weld'],(abs(lag)<.042)*speed*.86)
    teeth = abs(z*4-roll-np.rint(z*4-roll))
    add(rgb,i,c['steel'],(teeth<.102)*(top==bool(swap))*(.16+.44*low+.33*big)*speed)
    add(rgb,i,c['edge'],(teeth<.05)*(top!=bool(swap))*e.air*.8)
    rgb *= fade
    if solo:
        # The master link jumps to the fret on the attack and stays until
        # the next pitch. Its previous position cools to red behind it.
        i = idx
        pos = .66+.68*pitch
        dist = abs(d-pos)
        old = abs(d-(.66+.68*st['last']))
        power = min(1.,.14+to/5.)
        add(rgb,i,c['heat'],band(old,.135)*.57*np.exp(-note/.91)*power)
        add(rgb,i,c['heat'],band(dist,.12+.052*low)*power)
        add(rgb,i,c['scale'],band(dist,.098)*power*(.6+.45*low))
        add(rgb,i,c['weld'],band(dist,.038+.046*spark)*power*(.52+.86*spark))
        add(rgb,i,c['scale'],band(d,.11+.23*spark)*power*(.28+.68*spark))
    rgb *= strength
