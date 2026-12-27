"""Two emergency masks on the flight to Manila. The overhead boxes rattle as
the voice comes in. At the drop their lids blow off and the masks bounce to
the floor on ribbed hoses. Syllables pull one mask short, the other long.
Then gravity reverses, and finally the two passengers dance head to toe."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Manila - Ewan Pearson Mix", "artist":"Seelenluft", "bpm":125.0, "seconds":311}
SWATCHES = {"mask":"#ff5200", "bag":"#ffe8bb", "air":"#00efdf", "aisle":"#006e9d"}
KNOBS = {"slack":Knob(1,.5,1.5), "bounce":Knob(1,.25,1.75)}
PADS = {"pull":Pad("fire","mask"), "float":Pad("hold","air")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Progress from the centre of a locker across the roof, round the
    # corner and down a post, returning along the carpet. Two mirror paths.
    front = (z>.71) & (cube.posts | cube.corners | (cube.rails & (abs(x)<.78)))
    i = np.flatnonzero(front)
    a,b = np.abs(x[i]),y[i]
    along = np.where(cube.posts[i],2-b,np.where(b>0,a,4-a))
    elbow = np.where(b>0,1,3)+.46*(np.sign(b)*(a-.91)-b+np.sign(b)*.91)
    along = np.where(cube.corners[i],elbow,along).astype('f')
    j = np.flatnonzero(cube.rails & ~front & (abs(z)<.78))
    rear = np.flatnonzero(cube.posts & (z<0))
    return dict(s=Score(),h=Hero("voice",300,940),i=i,u=along,sign=np.sign(x[i]),
                diag=cube.diagonals[i],outside=(abs(x[i])>.9) | (abs(y[i])>.9),
                j=j,z=z[j],upper=y[j]>0,wing=np.sign(x[j]),rear=rear,ry=y[rear],
                ticks=0.,pull=9.,boom=9.,pop=9.,word=9.,pitch=.4,hand=1,turn=0,
                puff=0.,breath=0.,sway=0.,unlatched=0.,drop=0,start=0)


def put(rgb,i,w,tone):
    on = np.flatnonzero(w>.005)
    rgb[i[on]] += w[on,None]*tone


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(h=Hero("voice",300,940),pull=9.,boom=9.,pop=9.,word=9.,unlatched=0.,
                  start=0,drop=0,turn=0,puff=0.,sway=0.,breath=0.,ticks=0.)
    h = st['h']
    s = st['s'].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(drop=s.drops,start=e.beats)
        if f.track and f.track.phrase:
            ph = f.track.phrases
            st['drop'] = max(s.drops,sum(p.kind=='chorus' and (not j or ph[j-1].kind!='chorus')
                                            for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.12))
    n = e.beats-st['start']
    d = st['drop']
    scene,exchange,step = n//32%3,n//16%2,n//8%2
    st['ticks'] += b
    t = st['ticks']
    st['pull'] = 0. if f.pad['pull'].pressed else st['pull']+b
    st['boom'] = 0. if e.kick or s.drop else st['boom']+b
    st['pop'] = 0. if e.snap else st['pop']+b
    st['word'] += b
    if h.note or (h.on and abs(h.pitch-st['pitch'])>.21 and st['word']>.36):
        st.update(hand=-st['hand'],word=0.,pitch=h.pitch)
    word = max(h.level, np.exp(-st['word']/.42))
    st['sway'] += (st['hand']*(.14+.44*st['pitch'])*word-st['sway'])*(1-np.exp(-b/.14))
    st['breath'] += (e.rumble-st['breath'])*(1-np.exp(-b/.19))
    st['puff'] = max(e.crack,st['puff']*np.exp(-b/.58))
    bass,puff = st['breath'],st['puff']
    age = min(s.since,st['pull'])
    open_now = max(0.,min(1.,(10-age)/2))
    go = max(s.drive*min(1.,.16+1.55*f.energy),open_now)
    up = f.pad['float'].held
    build = np.clip(1-s.togo/10,0,1)
    # In turbulence the masks work part way loose. At release the elastic
    # pays out fast, overshoots and rings down over two beats.
    target = (.22+.27*go if not d else .46+.44*go)*(1-build)
    if up:
        target = .12
    st['unlatched'] += (target-st['unlatched'])*(1-np.exp(-b/1.3))
    uncoil = st['unlatched']
    if age<10 and not up:
        uncoil = (1-np.exp(-3*age)*np.cos(5*age))*open_now+(1-open_now)*uncoil
    i,side = st['i'],st['sign']
    inv = (d==2) ^ bool(exchange and scene==1)
    if d>=3:
        inv = (side>0)==bool(step)
    u = np.where(inv,4-st['u'],st['u'])
    spring = np.sin(6.1*min(1.,st['boom']))*np.exp(-1.8*st['boom'])
    sway = st['sway']*side if not exchange else st['sway']
    swing = np.sin(t*np.pi/(2 if scene==2 else 4))*(side if step else 1)
    reach = .62+1.62*uncoil*f.knob['slack']+.25*swing
    reach += .59*spring*go*f.knob['bounce']+sway*(.58+.42*go)
    pos = np.clip(reach,.36,3.62)
    # Rows of seat lights buckle away from the front on each low hit.
    j,z = st['j'],st['z']
    wave = z-.77+2.65*st['boom']+.12*st['wing']*(1-2*step)
    seats = (np.abs(wave)<.32+.13*bass) & ~st['upper']
    put(rgb,j,seats*(.27+.65*go),c['mask'])
    air = (np.abs(z+.74-2.22*st['pop'])<.34) & st['upper']
    put(rgb,j,air*(.25+.65*go),c['air'])
    # Cabin lights along the aisle tilt from port to starboard with the bass.
    lane = np.abs(z-.37*st['wing']*np.cos(t*1.57)-.24*(1-2*exchange))
    put(rgb,j,(lane<.08+.12*bass)*(.17+.54*go+.25*open_now),c['aisle'])
    rgb[j[(st['wing']>0)==(st['upper'] ^ bool(step))]] *= .09+.68*open_now
    j = st['rear']
    put(rgb,j,(np.abs(st['ry']-.52*np.sin(t*1.57))<.12+.19*puff)*go*(.09+.41*open_now),c['air'])
    # Door halves separate. The corrugations stretch, but keep their count.
    a = np.abs(u-.46)
    door = np.abs(a-.33*uncoil)<.155-.075*uncoil
    put(rgb,i,door*(.35+.32*e.thump+.34*open_now),c['air'])
    behind = pos-u
    folds = np.sin(6.283*(u*(7 if scene==1 else 5)/pos-.22*bass))
    tube = (u>.46) & (behind>.33) & (folds>-.05-.32*bass) & st['outside']
    put(rgb,i,tube*(.37+.41*bass+.26*open_now),c['air'])
    # The floor compresses under the dancers, then springs back.
    under = 4-u
    sole = np.abs(under-(.21+.75*min(st['boom']*1.8,1)))<.19+.16*go
    put(rgb,i,sole*max(0.,1-st['boom'])*(.44+.59*go),c['air'])
    hinges = st['diag'] & ((u<2)==bool(step))
    put(rgb,i,hinges*(.13+.36*bass+.42*open_now),c['aisle'])
    if open_now:
        put(rgb,i,((~st['outside'] & (folds>-.25)) | st['diag'])*(u>.72)*(u<3.32)*open_now*.76,c['air'])
    rgb *= s.light*(1-.82*build)
    # Orange bell with a black throat and bright rolled lip. Each syllable
    # picks a passenger. The clap inflates the translucent reservoir above it.
    gap = u-pos
    strength = np.where(side==st['hand'],.77+.45*word,.54+.27*go)
    bag = np.abs(gap+.37)<.085+.17*puff
    body = (gap>-.145) & (gap<.23+.095*word)
    lip = np.abs(gap-.29-.095*word)<.057+.032*open_now
    rgb[i[bag | body | lip]] *= .09
    put(rgb,i,bag*(.18+.48*puff+.22*open_now)*s.hero_light,c['bag'])
    put(rgb,i,body*strength*s.hero_light,c['mask'])
    put(rgb,i,lip*strength*s.hero_light,c['bag'])
    rgb *= min(1.,.2+3.7*f.energy)
