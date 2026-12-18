"""Kongsberg — Sølvbyen. 22x28 in wall map. Renders only; prep is in 01-04.

usage: python3 scripts/05_map.py [dpi] [--no-section]
"""
import sys, json, math, warnings, os
import numpy as np, rasterio, geopandas as gpd, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.patches import PathPatch, Rectangle, Polygon as MPoly, Circle
from matplotlib.transforms import Affine2D, Bbox
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D
from scipy import ndimage as ndi
from shapely.geometry import LineString, Point, box
from shapely.ops import linemerge, unary_union
from shapely import wkt as swkt
warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts')
from importlib import import_module
C = import_module('00_config'); import map_qa

DPI = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 80
SECTION = '--section' in sys.argv     # true-scale mine section (off by default)
OUT = 'output'; os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- fonts & palette
FD = 'fonts/static/'
def F(name): return FontProperties(fname=FD + name + '.ttf')
CIN_B, CIN_SB, CIN_M, CIN_R = F('Cinzel-Bold'), F('Cinzel-SemiBold'), F('Cinzel-Medium'), F('Cinzel-Regular')
COR_M, COR_SB, COR_B = F('CormorantGaramond-Medium'), F('CormorantGaramond-SemiBold'), F('CormorantGaramond-Bold')
COR_IM, COR_ISB = F('CormorantGaramond-Italic-Medium'), F('CormorantGaramond-Italic-SemiBold')
SYM = FontProperties(fname='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')

PAPER, HALO = '#F3ECD9', '#F7F2E4'
INK, INK2 = '#2E2A22', '#5A5242'
ACC, ACC_D = '#8E3B1E', '#5E2410'          # silver-works accent (rust)
WATER_L, WATER_T, WATER_F = '#4F7C8F', '#3F6E82', '#A9C3CA'
ROAD = '#6A5640'
PEAK_S, PEAK_T, ELEV_T = '#4A3A26', '#3A2D1B', '#5A4A33'

HAB = {  # habitat colors (before hillshade multiply)
    'gran':  '#4A6446',   # Norway spruce forest
    'furu':  '#8A916B',   # Scots pine forest
    'lauv':  '#A4AE70',   # deciduous (birch, aspen, alder)
    'ung':   '#BFBA96',   # young forest & clear-cuts (lidar canopy < ~3 m)
    'myr':   '#C7BD9A',   # bog / mire
    'dyrk':  '#DED4A8',   # farmland
    'apen':  '#D4CDB6',   # open land, bare rock
    'by':    '#E7DDC8',   # built-up (gardens/lots)
    'ind':   '#D9D0BF',   # industry
    'park':  '#CACB9C',   # sports, parks, cemeteries
    'brudd': '#C2BAAA',   # quarry / tip
    'vann':  WATER_F,
}
def rgb(h): h = h.lstrip('#'); return np.array([int(h[i:i+2], 16) for i in (0, 2, 4)]) / 255.

# ---------------------------------------------------------------- sheet geometry (inches)
SW, SH = 22.0, 28.0
MW = 19.0
MX = (SW - MW) / 2
MH = MW * (C.Y1 - C.Y0) / (C.X1 - C.X0)
MY = SH - 3.55 - MH                         # map face sits under the title block
fig = plt.figure(figsize=(SW, SH), dpi=DPI, facecolor=PAPER)
def fx(x): return x / SW
def fy(y): return y / SH
ax = fig.add_axes([fx(MX), fy(MY), fx(MW), fy(MH)])
ax.set_xlim(C.X0, C.X1); ax.set_ylim(C.Y0, C.Y1); ax.set_aspect('equal'); ax.axis('off')
M_PER_PT = (C.X1 - C.X0) / (MW * 72)        # map metres per typographic point

# paper grain
rng = np.random.default_rng(7)
grain = ndi.gaussian_filter(rng.normal(0, 1, (700, 550)), 0.8)
bg = fig.add_axes([0, 0, 1, 1], zorder=-10); bg.axis('off')
bg.imshow(grain, cmap='Greys', alpha=0.045, extent=[0, 1, 0, 1], aspect='auto')

# ---------------------------------------------------------------- rasters
src = rasterio.open('data/proc/dtm.tif'); tr = src.transform
c0, r0 = [int(round(v)) for v in ~tr * (C.X0, C.Y1)]
c1, r1 = [int(round(v)) for v in ~tr * (C.X1, C.Y0)]
S = (slice(r0, r1), slice(c0, c1))
dtm_full = src.read(1)
L = np.load('data/proc/layers.npz')
dtm = dtm_full[S].astype('float64')
lc, sp, chm, bldm = L['lc'][S], L['sp'][S], L['chm'][S], L['bld'][S]
dom = rasterio.open('data/proc/dom.tif').read(1)[S].astype('float64')
H, W = dtm.shape
RES = C.RES

def hillshade(z, res, ve=1.0, alt=38., azs=(315, 270, 360, 225, 45), ws=(.40, .20, .20, .12, .08)):
    gy, gx = np.gradient(z * ve, res)
    slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
    zen = np.radians(90 - alt); out = 0
    for a, w in zip(azs, ws):
        az = np.radians(a)
        out = out + w * (np.cos(zen) * np.cos(slope) + np.sin(zen) * np.sin(slope) * np.cos(az - aspect))
    return out, slope

zs = ndi.gaussian_filter(dtm, 1.0)
hs, slope = hillshade(zs, RES, ve=1.6)
lo, hi = np.percentile(hs, [1, 99.5]); hs = np.clip((hs - lo) / (hi - lo), 0, 1)
ao = np.clip((zs - ndi.gaussian_filter(zs, 18)) / 40., -1, 1)    # local relief
# canopy texture from the surface model (tree crowns), forest only
hsd, _ = hillshade(ndi.gaussian_filter(dom, 0.7), RES, ve=1.0)
lo, hi = np.percentile(hsd, [1, 99.5]); hsd = np.clip((hsd - lo) / (hi - lo), 0, 1)

# habitat colour field
col = np.zeros((H, W, 3))
def put(mask, hexc): col[mask] = rgb(hexc)
put(np.ones((H, W), bool), HAB['apen'])
forest = lc == 1
sp_f = np.where(forest & (sp == 0), 2, sp)          # unclassified forest cells -> pine (the common type)
for k, nm in ((1, 'gran'), (2, 'furu'), (3, 'lauv')):
    put(forest & (sp_f == k), HAB[nm])
# young forest / clear-cuts from lidar canopy height, softly
chs = ndi.gaussian_filter(chm, 1.5)
wy = np.clip((4.5 - chs) / 3.0, 0, 1) * forest
wy = ndi.gaussian_filter(wy, 1.0)
col = col * (1 - wy[..., None]) + rgb(HAB['ung'])[None, None] * wy[..., None]
put(lc == 2, HAB['myr']); put(lc == 3, HAB['dyrk']); put(lc == 6, HAB['by'])
put(lc == 7, HAB['ind']); put(lc == 8, HAB['park']); put(lc == 9, HAB['brudd'])
water = lc == 5
put(water, HAB['vann'])
# soften class edges a touch
col = np.stack([ndi.gaussian_filter(col[..., i], 0.6) for i in range(3)], -1)

shade = 0.60 + 0.62 * hs
fmask = (forest & (chs > 3)).astype(float); fmask = ndi.gaussian_filter(fmask, 1.0)
shade = shade * (1 - 0.22 * fmask) + (0.60 + 0.62 * hsd) * 0.22 * fmask
shade = shade * (1 + 0.10 * ao)
shade = np.where(water, 1.0, shade)
img = np.clip(col * shade[..., None], 0, 1)
# bog symbol: short horizontal dashes
yy, xx = np.mgrid[0:H, 0:W]
dash = ((yy % 11) == 0) & (((xx + (yy // 11) * 5) % 13) < 4)
bog = (lc == 2) & dash
img[bog] = img[bog] * 0.78 + rgb('#5E6B4E') * 0.22
# buildings: lidar footprints + small squares at register points not already covered
INKB, SEF = rgb('#3B332A'), rgb('#7B4B2C')
img[bldm > 0] = INKB
ax.imshow(img, extent=[C.X0, C.X1, C.Y0, C.Y1], interpolation='antialiased', zorder=1)

# ---------------------------------------------------------------- vector data
CLIP = box(C.X0 - 50, C.Y0 - 50, C.X1 + 50, C.Y1 + 50)
def rd(layer, kind='n50'):
    d = gpd.GeoDataFrame(pd.concat([gpd.read_file(p, layer=layer, bbox=(C.X0 - 300, C.Y0 - 300, C.X1 + 300, C.Y1 + 300))
                                    for p in C.gdbs(kind)]), crs=25832)
    d['geometry'] = d.geometry.intersection(CLIP); return d[~d.geometry.is_empty]

# contours (50 m faint, 100 m index)
lev = np.arange(100, 950, 50)
zc = ndi.gaussian_filter(dtm, 4)
xs = np.linspace(C.X0, C.X1, W); ysr = np.linspace(C.Y1, C.Y0, H)
cs = ax.contour(xs, ysr, zc, levels=[l for l in lev if l % 100], colors='#3E3020', linewidths=0.2, alpha=0.11, zorder=2)
cs2 = ax.contour(xs, ysr, zc, levels=[l for l in lev if l % 100 == 0], colors='#3E3020', linewidths=0.38, alpha=0.2, zorder=2)

ard = rd('N50_Arealdekke_omrade')
wat = ard[ard.objtype.isin(['Innsjø', 'InnsjøRegulert', 'Elv'])]
for g in wat.geometry:
    for p in getattr(g, 'geoms', [g]):
        if p.geom_type != 'Polygon': continue
        ax.add_patch(MPoly(np.asarray(p.exterior.coords), closed=True, fill=False, ec=WATER_L, lw=0.35, alpha=0.8, zorder=3))
streams = rd('N50_Arealdekke_senterlinje')
for g in streams[streams.objtype == 'ElvBekk'].geometry:
    for l in getattr(g, 'geoms', [g]):
        if l.geom_type == 'LineString':
            x, y = l.xy; ax.plot(x, y, color=WATER_L, lw=0.45, alpha=0.85, solid_capstyle='round', zorder=3)

# buildings from the property register (Matrikkelen) where lidar found no footprint
B = rd('bygning', 'bygning')
B = B[B.bygningsstatus.isin(['TB', 'FA', 'MB', 'MT', 'MF', 'FS']) & ~B.bygningstype.between(181, 183)]
bx = ((B.geometry.x - C.X0) / RES).astype(int).clip(0, W - 1); by = ((C.Y1 - B.geometry.y) / RES).astype(int).clip(0, H - 1)
cov = ndi.binary_dilation(bldm > 0, iterations=2)[by, bx]
Bn = B[~cov]
sq = 3.6 / M_PER_PT       # points: ~3.6 m half-size marker drawn in pt below
ax.scatter(Bn.geometry.x, Bn.geometry.y, s=(7.5 / M_PER_PT) ** 2, marker='s', c='#3B332A', lw=0, zorder=4)
sef = B[B.harsefrakminne == 1]
ax.scatter(sef.geometry.x, sef.geometry.y, s=(9.5 / M_PER_PT) ** 2, marker='s', c='#7B4B2C', lw=0, zorder=4.2)

# roads & rail
R = rd('N50_Samferdsel_senterlinje')
def draw_lines(gs, **kw):
    for g in gs:
        for l in getattr(g, 'geoms', [g]):
            if l.geom_type == 'LineString':
                x, y = l.xy; ax.plot(x, y, solid_capstyle='round', solid_joinstyle='round', **kw)
veg = R[R.objtype == 'Veglenke']
draw_lines(veg[veg.typeveg == 'sti'].geometry, color=ROAD, lw=0.4, ls=(0, (2, 1.6)), alpha=0.65, zorder=5)
draw_lines(veg[veg.typeveg == 'traktorveg'].geometry, color=ROAD, lw=0.45, ls=(0, (4, 1.5)), alpha=0.6, zorder=5)
draw_lines(veg[veg.vegkategori.isin(['P', 'K'])].geometry, color=ROAD, lw=0.55, alpha=0.85, zorder=5.1)
draw_lines(veg[veg.vegkategori == 'F'].geometry, color=HALO, lw=1.9, zorder=5.2)
draw_lines(veg[veg.vegkategori == 'F'].geometry, color=ROAD, lw=1.0, zorder=5.3)
draw_lines(veg[veg.vegkategori == 'E'].geometry, color=ROAD, lw=2.5, zorder=5.4)
draw_lines(veg[veg.vegkategori == 'E'].geometry, color='#E9D9B4', lw=1.4, zorder=5.5)
rail = R[R.objtype == 'Bane']
draw_lines(rail.geometry, color='#2E2A22', lw=1.3, zorder=5.6)
draw_lines(rail.geometry, color=HALO, lw=0.7, ls=(0, (5, 5)), zorder=5.7)
# dams (N50) as short dark strokes
DAMS = rd('N50_BygningerOgAnlegg_senterlinje'); DAMS = DAMS[DAMS.objtype == 'Dam']
draw_lines(DAMS.geometry, color='#2F3B40', lw=1.2, zorder=5.8)

# ore provinces: Overberget & Underberget (NGU)
prov = gpd.read_file('data/raw/ngu_malmprovins.geojson').to_crs(25832)
prov = prov[prov['navnRåstoffobj'].isin(['Overberget', 'Underberget'])]
for g in prov.geometry:
    for p in getattr(g, 'geoms', [g]):
        ax.add_patch(MPoly(np.asarray(p.exterior.coords), closed=True, fill=True, fc=ACC, alpha=0.06, ec='none', zorder=6))
        ax.add_patch(MPoly(np.asarray(p.exterior.coords), closed=True, fill=False, ec=ACC, lw=0.8, ls=(0, (1.2, 2.2)), alpha=0.75, zorder=6))

# ---------------------------------------------------------------- mines
mines = pd.DataFrame(json.load(open('data/proc/mines.json')))
mines = mines[(mines.metal == 'Sølv') & mines.x.between(C.X0 + 60, C.X1 - 60) & mines.y.between(C.Y0 + 60, C.Y1 - 60)].copy()
def kind(n):
    n = n.lower()
    if 'stoll' in n: return 'stoll'
    if 'lichtloch' in n: return 'lichtloch'
    if 'skjerp' in n: return 'skjerp'
    return 'gruve'
mines['kind'] = mines.name.map(kind)
mines = mines.drop_duplicates('name')
# Labels (Norwegian / German as recorded by NGU), English in () for the important ones
TRANS = {
    'Kongens gruve': "The King's Mine",
    'Gottes Hülfe in der Noth': "God's Help in Need",
    'Haus Sachsen gruve': 'House of Saxony',
    'Gott allein die Ehre': 'Glory to God Alone',
    'Segen Gottes grube': "God's Blessing",
    'Mildigkeit Gottes gruve': "God's Mercy",
    'Bestandige Liebe gruve': 'Steadfast Love',
}
PEAK_TRANS = {'Gyldenløvefjell': 'Golden Lion Mountain'}
T1 = ['Kongens gruve', 'Gottes Hülfe in der Noth']
T2 = ['Armen gruve', 'Samuel gruve', 'Haus Sachsen gruve', 'Christian VII stoll', 'Fredriks stoll',
      'Underbergstollen', 'Gott allein die Ehre', 'Segen Gottes grube', 'Kronprinsens gruve',
      'Christian VII gruve', 'Mildigkeit Gottes gruve', 'Jondalen gruve', 'Fredrik IV gruve',
      'Gml. Justis grube', 'Else gruve', 'Morgenstjerne gruver', 'Knutegruvene']
def tier(r):
    if r['name'] in T1: return 1
    if r['name'] in T2: return 2
    return 3 if r['kind'] == 'gruve' else 4
mines['tier'] = mines.apply(tier, axis=1)
SIZE = {1: 10.2, 2: 8.0, 3: 6.6, 4: 6.0}
FONT = {1: COR_ISB, 2: COR_ISB, 3: COR_IM, 4: COR_IM}
mines = mines.sort_values(['tier', 'y'], ascending=[True, False])

halo = lambda w=1.8, a=0.8: [pe.withStroke(linewidth=w, foreground=HALO, alpha=a)]
MSZ = {'gruve': 8.5, 'stoll': 8, 'lichtloch': 5, 'skjerp': 3.6}
for _, r in mines.iterrows():
    k = r['kind']; s = MSZ[k] * (1.25 if r['tier'] == 1 else 1)
    if k == 'gruve':
        ax.text(r.x, r.y, '\u2692', fontproperties=SYM, fontsize=s, color=ACC_D, ha='center', va='center',
                zorder=9, path_effects=halo(2.0, 0.9), gid='qa-skip')
    elif k == 'stoll':   # adit portal: half-circle mouth
        ax.plot([r.x], [r.y], marker=matplotlib.markers.MarkerStyle('o', fillstyle='left'), ms=s * 0.8,
                mfc=ACC_D, mec=ACC_D, mew=0.6, zorder=9, path_effects=halo(1.8, 0.9))
    elif k == 'lichtloch':
        ax.plot([r.x], [r.y], 'o', ms=s, mfc='none', mec=ACC_D, mew=0.9, zorder=9, path_effects=halo(1.8, 0.9))
    else:
        ax.plot([r.x], [r.y], 'o', ms=s, mfc=ACC, mec=HALO, mew=0.5, zorder=9)

# ---------------------------------------------------------------- label engine
fig.canvas.draw(); REN = fig.canvas.get_renderer()
PX = DPI / 72.
placed = []
axbb = ax.get_window_extent(REN)
def bbox_of(t, pad=1.2):
    b = t.get_window_extent(REN); p = pad * PX
    return Bbox([[b.x0 - p, b.y0 - p], [b.x1 + p, b.y1 + p]])
def hit(b): return any(b.overlaps(o) for o in placed)
def inside(b, m=3): return b.x0 > axbb.x0 + m * PX and b.x1 < axbb.x1 - m * PX and b.y0 > axbb.y0 + m * PX and b.y1 < axbb.y1 - m * PX
def reserve_pt(x, y, r_pt):
    X, Y = ax.transData.transform((x, y)); r = r_pt * PX
    placed.append(Bbox([[X - r, Y - r], [X + r, Y + r]]))
for _, r in mines.iterrows(): reserve_pt(r.x, r.y, MSZ[r['kind']] * 0.42)
# reserve the scale/compass box (lower left) before any label is placed
BOX = (C.X0 + 260, C.Y0 + 260, 3300, 900)
placed.append(Bbox([ax.transData.transform((BOX[0] - 60, BOX[1] - 60)), ax.transData.transform((BOX[0] + BOX[2] + 60, BOX[1] + BOX[3] + 60))]))

CANDS = [(1, 0, 'left', 'center'), (-1, 0, 'right', 'center'), (0, 1, 'center', 'bottom'), (0, -1, 'center', 'top'),
         (.75, .75, 'left', 'bottom'), (-.75, .75, 'right', 'bottom'), (.75, -.75, 'left', 'top'), (-.75, -.75, 'right', 'top')]
unlabelled = []
def place(x, y, text, size, font, color, gap_pt=4.5, sub=None, sub_size=None, sub_font=None, z=10, w=1.8,
          cands=None, far=True, tag=None, leader=False, sym_pt=3.0):
    """Point label beside x,y (optionally a smaller second line stacked under it), first free candidate wins;
    with leader=True, fall back to a thin leader line to a label up to ~0.6 in away."""
    cl = cands or CANDS
    if sub: sub_size = max(sub_size, 6.0)
    rings = [1.0, 1.9] if (far and not leader) else [1.0]
    for ring in rings:
        for dx, dy, ha, va in cl:
            ox, oy = dx * gap_pt * ring * M_PER_PT, dy * gap_pt * ring * M_PER_PT
            if not sub:
                arts = [ax.text(x + ox, y + oy, text, fontproperties=font, fontsize=size, color=color, ha=ha, va=va,
                                zorder=z, path_effects=halo(w))]
            else:
                t1 = ax.text(x + ox, y, text, fontproperties=font, fontsize=size, color=color, ha=ha, va='top', zorder=z, path_effects=halo(w))
                b1 = t1.get_window_extent(REN); hm = b1.height / PX * M_PER_PT + 0.4 * M_PER_PT
                t2 = ax.text(x + ox, y - hm, sub, fontproperties=sub_font, fontsize=sub_size, color=color, ha=ha, va='top', zorder=z, path_effects=halo(w))
                b2 = t2.get_window_extent(REN); tot = hm + b2.height / PX * M_PER_PT
                if va == 'center': ytop = y + oy + tot / 2
                elif va == 'bottom': ytop = y + oy + tot
                else: ytop = y + oy
                t1.set_position((x + ox, ytop)); t2.set_position((x + ox, ytop - hm))
                arts = [t1, t2]
            bbs = [bbox_of(a) for a in arts]
            if len(bbs) == 2:   # the pair may touch each other; QA pads less than we do
                bbs = [Bbox.union(bbs)]
            if all(inside(b) for b in bbs) and not any(hit(b) for b in bbs):
                placed.extend(bbs); return arts
            for a in arts: a.remove()
    if leader:
        r = _leader_place(x, y, text, size, font, color, sub, sub_size, sub_font, z, w, sym_pt)
        if r: return r
    unlabelled.append(text); return None

LEADERS = []
def _seg_hits(p, q, boxes, skip_r_px):
    n = 24
    for i in range(1, n + 1):
        t = i / n; X = p[0] + (q[0] - p[0]) * t; Y = p[1] + (q[1] - p[1]) * t
        if math.hypot(X - p[0], Y - p[1]) < skip_r_px: continue
        for b in boxes:
            if b.x0 <= X <= b.x1 and b.y0 <= Y <= b.y1: return True
    return False
def _cross(p1, p2, p3, p4):
    def o(a, b, c): return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return o(p1, p2, p3) != o(p1, p2, p4) and o(p3, p4, p1) != o(p3, p4, p2)
def _leader_place(x, y, text, size, font, color, sub, sub_size, sub_font, z, w, sym_pt):
    P = ax.transData.transform((x, y))
    for dist_pt in (14, 20, 27, 35, 44):
        for k in range(16):
            ang = 2 * math.pi * k / 16 + 0.2
            lx, ly = x + math.cos(ang) * dist_pt * M_PER_PT, y + math.sin(ang) * dist_pt * M_PER_PT
            ha = 'left' if math.cos(ang) > 0.3 else ('right' if math.cos(ang) < -0.3 else 'center')
            va = 'bottom' if math.sin(ang) > 0.3 else ('top' if math.sin(ang) < -0.3 else 'center')
            arts = place(lx, ly, text, size, font, color, gap_pt=0, sub=sub, sub_size=sub_size, sub_font=sub_font, z=z, w=w,
                         cands=[(0, 0, ha, va)], far=False)
            if arts is None:
                unlabelled.pop(); continue
            bb = Bbox.union([bbox_of(a, 0) for a in arts])
            # leader end: nearest point of label box
            Q = (min(max(P[0], bb.x0), bb.x1), min(max(P[1], bb.y0), bb.y1))
            others = [b for b in placed if not (b.x0 <= Q[0] + 1 and b.x1 >= Q[0] - 1 and b.y0 <= Q[1] + 1 and b.y1 >= Q[1] - 1)]
            bad = _seg_hits(P, Q, others, (sym_pt + 1.5) * PX) or any(_cross(P, Q, a, b) for a, b in LEADERS)
            if bad:
                for a in arts: a.remove()
                del placed[-1]; continue
            d = math.hypot(Q[0] - P[0], Q[1] - P[1]); u = ((Q[0] - P[0]) / d, (Q[1] - P[1]) / d)
            P2 = (P[0] + u[0] * (sym_pt + 1.0) * PX, P[1] + u[1] * (sym_pt + 1.0) * PX)
            inv = ax.transData.inverted()
            a0, a1 = inv.transform(P2), inv.transform(Q)
            ax.plot([a0[0], a1[0]], [a0[1], a1[1]], color=color, lw=0.5, solid_capstyle='round', zorder=z - 0.5, gid='leader')
            LEADERS.append((P2, Q))
            for i in range(1, 6):
                t = i / 6; X = P2[0] + (Q[0] - P2[0]) * t; Y = P2[1] + (Q[1] - P2[1]) * t
                placed.append(Bbox([[X - 1.2 * PX, Y - 1.2 * PX], [X + 1.2 * PX, Y + 1.2 * PX]]))
            return arts
    return None

# ---------------------------------------------------------------- title cartouche (on the map face, upper right)
# The title sits above the map; nothing reserved here.

# ---------------------------------------------------------------- 1. subject: mines
for _, r in mines.iterrows():
    t = r['tier']; nm = r['name']
    sub = TRANS.get(nm)
    place(r.x, r.y, nm, SIZE[t], FONT[t], ACC_D if t <= 2 else ACC, gap_pt=MSZ[r['kind']] * 0.55 + 1.5,
          sub=f'({sub})' if sub else None, sub_size=SIZE[t] * 0.78, sub_font=COR_IM, w=1.7,
          leader=t <= 3, sym_pt=MSZ[r['kind']] * 0.5, far=t >= 3)

N = gpd.read_file('data/proc/names.gpkg', bbox=(C.X0, C.Y0, C.X1, C.Y1))
def nm(name, typ=None):
    d = N[N['name'] == name]
    if typ: d = d[d['type'] == typ]
    return d.iloc[0] if len(d) else None
# ---------------------------------------------------------------- 4. town, landmarks
r = nm('Saggrenda')
place(r.geometry.x, r.geometry.y, 'SAGGRENDA', 8.6, CIN_SB, '#2C2418', gap_pt=1.0, cands=[(0, 0, 'center', 'center')] + CANDS,
      leader=True, sym_pt=1.0)
LAND = [  # (name in data, label, english, size, font, color)
    ('Kongsberg kirke', 'Kongsberg kirke', 'church, 1761', 7.8, COR_SB, INK),
    ('Bergverksmuseet', 'Bergverksmuseet', 'Mining Museum', 7.6, COR_SB, INK),
    ('Sølvgruvene', 'Sølvgruvene', 'The Silver Mines', 8.0, COR_SB, ACC_D),
    ('Kongsberg våpenfabrikk', 'Kongsberg våpenfabrikk', 'Arms Factory, 1814', 7.2, COR_SB, INK),
    ('Lågendalsmuseet', 'Lågdalsmuseet', 'museum', 6.8, COR_M, INK),
    ('Hannibalbakken', 'Hannibalbakken', 'ski jump', 6.8, COR_M, INK),
    ('Kongsberg stasjon', 'Kongsberg stasjon', None, 6.8, COR_M, INK),
    ('Saggrenda stasjon', 'Saggrenda stasjon', None, 6.4, COR_M, INK),
    ('Bergmannsstien', 'Bergmannsstien', "Miners' Path", 6.6, COR_IM, INK2),
    ('Hjulstue', 'Hjulstue', 'water-wheel house', 6.4, COR_IM, INK2),
]
for key, lab, en, s, f, c in LAND:
    r = nm(key)
    if r is None: unlabelled.append(key); continue
    x, y = r.geometry.x, r.geometry.y
    if key in ('Kongsberg kirke', 'Bergverksmuseet', 'Sølvgruvene', 'Kongsberg våpenfabrikk'):
        ax.plot([x], [y], 'o', ms=3.4, mfc=c, mec=HALO, mew=0.6, zorder=9); reserve_pt(x, y, 2.4)
    place(x, y, lab, s, f, c, gap_pt=3.6, sub=f'({en})' if en else None, sub_size=s * 0.8, sub_font=COR_IM,
          leader=key in ('Kongsberg kirke', 'Bergverksmuseet', 'Sølvgruvene', 'Kongsberg våpenfabrikk'), sym_pt=2.0)

PLACES = [('Jondalen', 8.6), ('Skollenborg', 8.2), ('Raumyr', 7.4), ('Gamlegrendåsen', 7.4),
          ('Rudsmoen', 7.2), ('Skavanger', 7.2), ('Sandsværmoen', 7.2), ('Knutehytta', 6.4), ('Kongensdamhytta', 6.4)]
for p, s in PLACES:
    r = nm(p)
    if r is None: unlabelled.append(p); continue
    place(r.geometry.x, r.geometry.y, p.upper() if s >= 8 else p, s, CIN_SB if s >= 8 else COR_SB, '#2C2418', gap_pt=1.0,
          cands=[(0, 0, 'center', 'center')] + CANDS, leader=(p == 'Saggrenda'), sym_pt=1.0)

# ---------------------------------------------------------------- 2. water labels: river on path
def path_label(line, text, size, font, color, spacing=0.6, gid_alpha=0.95, offset_pt=0):
    """Glyph-by-glyph text along a shapely LineString (data coords), upright."""
    tp_w = []
    for ch in text:
        tpc = TextPath((0, 0), ch, size=size, prop=font); tp_w.append(tpc.get_extents().width if ch != ' ' else size * 0.28)
    adv = [w + spacing for w in tp_w]; total = sum(adv) * M_PER_PT
    L = line.length; start = (L - total) / 2
    if start < 0: return False
    # read left->right
    p0, p1 = line.interpolate(start), line.interpolate(start + total)
    if p1.x < p0.x: line = LineString(list(line.coords)[::-1])
    s = start; patches = []
    for ch, a, w in zip(text, adv, tp_w):
        mid = s + a * M_PER_PT / 2
        pa, pb = line.interpolate(max(mid - 6 * M_PER_PT, 0)), line.interpolate(min(mid + 6 * M_PER_PT, L))
        ang = math.atan2(pb.y - pa.y, pb.x - pa.x)
        pm = line.interpolate(mid)
        if ch != ' ':
            tpc = TextPath((0, 0), ch, size=size, prop=font)
            ext = tpc.get_extents()
            trf = (Affine2D().translate(-ext.x0 - ext.width / 2, -size * 0.32 + offset_pt).scale(M_PER_PT)
                   .rotate(ang).translate(pm.x, pm.y))
            pp = PathPatch(trf.transform_path(tpc), fc=color, ec='none', alpha=gid_alpha, zorder=8,
                           path_effects=[pe.withStroke(linewidth=1.6, foreground=HALO, alpha=0.75)])
            ax.add_patch(pp); patches.append(pp)
        s += a * M_PER_PT
    for pp in patches: map_qa.add_path_label(pp, text, size)
    fig.canvas.draw()
    bbs = [bbox_of(pp, 0.5) for pp in patches]
    if any(hit(b) for b in bbs) or not all(inside(b) for b in bbs):
        for pp in patches: pp.remove()
        return False
    placed.extend(bbs); return True

def smooth_line(l, n=7):
    xy = np.asarray(l.coords); 
    if len(xy) < 4: return l
    xs_ = ndi.gaussian_filter1d(xy[:, 0], n, mode='nearest'); ys_ = ndi.gaussian_filter1d(xy[:, 1], n, mode='nearest')
    return LineString(np.c_[xs_, ys_])

river = streams[streams.objtype.isin(['ElvMidtlinje'])]
riv = linemerge(unary_union(list(river.geometry)))
rivs = sorted(getattr(riv, 'geoms', [riv]), key=lambda g: -g.length)
lagen = rivs[0]
def sub_line(l, a, b):
    from shapely.ops import substring
    return substring(l, a, b)
lagen_s = smooth_line(lagen.simplify(10).segmentize(20), 9)
# try a few stretches for Numedalslågen (north of town and south of town)
for frac in (0.18, 0.78, 0.30, 0.62, 0.10, 0.88):
    Lr = lagen_s.length; c = frac * Lr; span = 900
    seg = sub_line(lagen_s, max(c - span, 0), min(c + span, Lr))
    if path_label(seg, 'Numedalslågen', 10.5, COR_ISB, WATER_T, spacing=1.2): break
else:
    unlabelled.append('Numedalslågen')

for e in ['Kobberbergselva', 'Jondalselva', 'Tverrelva', 'Pukkverkelva']:
    r = nm(e)
    if r is None or not r.shape_wkt: continue
    g = swkt.loads(r.shape_wkt).intersection(CLIP)
    g = max(getattr(g, 'geoms', [g]), key=lambda q: q.length) if not g.is_empty else None
    if g is None or g.length < 1200: continue
    gs = smooth_line(g.simplify(8).segmentize(15), 8)
    ok = False
    for frac in (0.5, 0.35, 0.65, 0.25, 0.75):
        c = frac * gs.length
        seg = sub_line(gs, max(c - 500, 0), min(c + 500, gs.length))
        if path_label(seg, e, 7.4, COR_IM, WATER_T, spacing=0.8): ok = True; break
    if not ok: unlabelled.append(e)

# waterfalls & dams of the silver works
for fname in ['Nybrufoss', 'Gravenfoss', 'Kloppfoss']:
    r = nm(fname)
    if r is not None:
        sub = '(Nybru falls)' if fname == 'Nybrufoss' else None
        place(r.geometry.x, r.geometry.y, fname, 7.6 if fname == 'Nybrufoss' else 6.6, COR_ISB, WATER_T, gap_pt=3,
              sub=sub, sub_size=6.0, sub_font=COR_IM)
DAMN = N[N['name'].str.contains(r'dam', case=False) & N['type'].isin(['dam', 'tjern'])]
for _, r in DAMN.iterrows():
    place(r.geometry.x, r.geometry.y, r['name'], 6.2, COR_IM, WATER_T, gap_pt=3, far=False)

# ---------------------------------------------------------------- 3. peaks
def summit(x, y, rad=160):
    c, rr = int((x - C.X0) / RES), int((C.Y1 - y) / RES); k = int(rad / RES)
    sub = dtm[max(rr - k, 0):rr + k, max(c - k, 0):c + k]
    i = np.unravel_index(np.nanargmax(sub), sub.shape)
    return C.X0 + (max(c - k, 0) + i[1] + .5) * RES, C.Y1 - (max(rr - k, 0) + i[0] + .5) * RES, float(sub[i])
PEAKS = [('Jonsknuten', 1), ('Kongeberget', 2), ('Svartås', 2), ('Vollåsen', 2), ('Gyldenløvefjell', 3),
         ('Sankt Andreasfjell', 3), ('Skjerpåsen', 3), ('Segen-Gottesåsen', 3), ('Haus Gabelåsen', 3),
         ('Kolknuten', 3), ('Storåsen', 3), ('Kjerkebergåsen', 3), ('Jondalsåsen', 3), ('Pikeråsen', 3)]
PK = {1: 9.6, 2: 7.8, 3: 6.8}
for pname, t in PEAKS:
    r = nm(pname)
    if r is None: continue
    x, y, z = summit(r.geometry.x, r.geometry.y, 260 if t == 1 else 160)
    reserve_pt(x, y, 3.2)
    zt = f'{z:,.0f} m'.replace(',', ' ')
    arts = place(x, y, pname, PK[t], COR_SB, PEAK_T, gap_pt=4.6, sub=(f'({PEAK_TRANS[pname]})  {zt}' if pname in PEAK_TRANS else zt), sub_size=PK[t] * 0.82,
          sub_font=COR_IM, cands=CANDS[:2] + CANDS[4:])
    if arts: ax.plot([x], [y], marker='^', ms=6.5 if t == 1 else 4.6, color=PEAK_S, mec=HALO, mew=0.5, zorder=9)
    else: placed.pop()

# town name, large spaced caps
r = nm('Kongsberg', 'by')
tx, ty = r.geometry.x + 250, r.geometry.y + 380
for dx, dy in [(0, 0), (0, 300), (300, 0), (-300, 200), (0, -300), (400, 400), (-400, 0)]:
    t = ax.text(tx + dx, ty + dy, '  '.join('KONGSBERG'), fontproperties=CIN_SB, fontsize=15, color='#2C2418', alpha=0.82,
                ha='center', va='center', zorder=11, path_effects=halo(2.0, 0.6), gid='area')
    b = bbox_of(t)
    if not hit(b) and inside(b): placed.append(b); break
    t.remove()
else: unlabelled.append('KONGSBERG')

# ore-field area names
for _, p in prov.iterrows():
    c = p.geometry.representative_point(); name = p['navnRåstoffobj'].upper()
    ok = False
    g = p.geometry; mrr = g.minimum_rotated_rectangle; xy = np.asarray(mrr.exterior.coords)
    e1, e2 = xy[1] - xy[0], xy[2] - xy[1]; long = e1 if np.hypot(*e1) > np.hypot(*e2) else e2
    rot = math.degrees(math.atan2(long[1], long[0])); rot = rot - 180 if rot > 90 else (rot + 180 if rot < -90 else rot)
    cands_pts = [c] + [g.interpolate(f, normalized=True) for f in []]
    ln = LineString([g.centroid.coords[0], (g.centroid.x + long[0], g.centroid.y + long[1])])
    short = e2 if long is e1 else e1
    trials = [(f, q) for f in (0, 0.12, -0.12, 0.24, -0.24, 0.36, -0.36) for q in (0, 0.3, -0.3, 0.6, -0.6)]
    for (f, q), fs_ in [(t_, sz) for sz in (10, 8.6) for t_ in trials]:
        pt = (c.x + long[0] * f + short[0] * q, c.y + long[1] * f + short[1] * q)
        t = ax.text(pt[0], pt[1], ' '.join(name), fontproperties=CIN_M, fontsize=fs_, color=ACC_D, alpha=0.7,
                    ha='center', va='center', rotation=rot, rotation_mode='anchor', zorder=7.5, gid='area', path_effects=halo(1.6, 0.5))
        b = bbox_of(t)
        if not hit(b) and inside(b): placed.append(b); ok = True; break
        t.remove()
    if not ok: unlabelled.append(name)

# ---------------------------------------------------------------- frame, graticule, scale, compass
for lw, off in [(2.4, 0.0), (0.6, 0.09)]:
    o = off
    fig.add_artist(Rectangle((fx(MX - o), fy(MY - o)), fx(MW + 2 * o), fy(MH + 2 * o), fill=False, ec=INK, lw=lw, transform=fig.transFigure, zorder=20))
from pyproj import Transformer
T = Transformer.from_crs(25832, 4326, always_xy=True); Ti = Transformer.from_crs(4326, 25832, always_xy=True)
def ddm(v, h):
    d = int(v); m = round((v - d) * 60)
    return f"{d}°{m:02d}′{h}"
def d2f(x, y):
    X, Y = ax.transData.transform((x, y)); return fig.transFigure.inverted().transform((X, Y))
for lon in np.arange(9.50, 9.72, 0.05):
    x, _ = Ti.transform(lon, 59.665)
    if C.X0 + 200 < x < C.X1 - 200:
        for yy, sgn, va in [(C.Y0, -1, 'top')]:
            ax.plot([x, x], [yy, yy + sgn * 140], color=INK, lw=0.6, zorder=21, clip_on=False)
            fxp, fyp = d2f(x, yy + sgn * 230)
            fig.text(fxp, fyp, ddm(lon, 'E'), fontproperties=COR_M, fontsize=8.5, color=INK2, ha='center', va=va)
for lat in np.arange(59.60, 59.73, 1 / 60 * 2):
    _, y = Ti.transform(9.60, lat)
    if C.Y0 + 200 < y < C.Y1 - 200:
        for xx, sgn, ha in [(C.X0, -1, 'right'), (C.X1, 1, 'left')]:
            ax.plot([xx, xx + sgn * 140], [y, y], color=INK, lw=0.6, zorder=21, clip_on=False)
            fxp, fyp = d2f(xx + sgn * 200, y)
            fig.text(fxp, fyp, ddm(lat, 'N'), fontproperties=COR_M, fontsize=8.5, color=INK2, ha=ha, va='center', rotation=90)

# scale + compass box, lower left of map face
bx0, by0, bw, bh = BOX
ax.add_patch(Rectangle((bx0, by0), bw, bh, fc=HALO, ec=INK, lw=0.9, alpha=0.93, zorder=22))
ax.add_patch(Rectangle((bx0 + 45, by0 + 45), bw - 90, bh - 90, fill=False, ec=INK, lw=0.35, zorder=22))
sx = bx0 + 300; syk = by0 + 540
for i in range(4):
    ax.add_patch(Rectangle((sx + i * 500, syk), 500, 55, fc=INK if i % 2 == 0 else HALO, ec=INK, lw=0.5, zorder=23))
for i, lab in enumerate(['0', '0.5', '1', '1.5', '2 km']):
    ax.text(sx + i * 500, syk + 95, lab, fontproperties=COR_M, fontsize=7.5, color=INK, ha='center', va='bottom', zorder=23)
mi = 1609.344; sym = by0 + 300
for i in range(2):
    ax.add_patch(Rectangle((sx + i * mi / 2, sym), mi / 2, 55, fc=INK if i % 2 == 0 else HALO, ec=INK, lw=0.5, zorder=23))
for i, lab in enumerate(['0', '½', '1 mi']):
    ax.text(sx + i * mi / 2, sym - 40, lab, fontproperties=COR_M, fontsize=7.5, color=INK, ha='center', va='top', zorder=23)
SCALE = round((C.X1 - C.X0) / (MW * 0.0254), -2)
ax.text(sx + 1609 + 160, sym + 28, f"1 : {SCALE:,.0f}".replace(',', ' '), fontproperties=COR_IM, fontsize=8, color=INK2,
        ha='left', va='center', zorder=23)
# compass: its own compartment at the right end of the box, needle centred in it
cw = 640; cl = bx0 + bw - 45 - cw
ax.plot([cl, cl], [by0 + 45, by0 + bh - 45], color=INK, lw=0.35, zorder=23)
cx = cl + cw / 2; top, bot, hw = by0 + bh / 2 + 175, by0 + bh / 2 - 300, 78
waist = (top + bot) / 2 - 40
ax.add_patch(MPoly([[cx, top], [cx + hw, waist], [cx, bot], [cx - hw, waist]], closed=True, fc=HALO, ec=INK, lw=0.5, zorder=23))
ax.add_patch(MPoly([[cx, top], [cx + hw, waist], [cx, waist + 30], [cx, top]], closed=True, fc=INK, ec=INK, lw=0.4, zorder=23.1))
ax.add_patch(MPoly([[cx, top], [cx - hw, waist], [cx, waist + 30]], closed=True, fc=INK2, ec=INK, lw=0.4, zorder=23.1))
ax.text(cx, top + 35, 'N', fontproperties=CIN_SB, fontsize=8.5, color=INK, ha='center', va='bottom', zorder=23)
placed.append(Bbox([ax.transData.transform((bx0, by0)), ax.transData.transform((bx0 + bw, by0 + bh))]))

# ---------------------------------------------------------------- title block (top)
TY = SH - 0.55
fig.text(fx(SW / 2), fy(TY - 0.30), 'K O N G S B E R G', fontproperties=CIN_B, fontsize=50, color=INK, ha='center', va='top', gid='title')
fig.text(fx(SW / 2), fy(TY - 1.30), 'Sølvbyen  ·  the Silver Town', fontproperties=COR_ISB, fontsize=27, color=ACC, ha='center', va='top', gid='title')
# ornament rule with diamond
oy = TY - 1.88
fig.add_artist(Line2D([fx(SW / 2 - 3.4), fx(SW / 2 - 0.18)], [fy(oy), fy(oy)], color=INK2, lw=0.7, transform=fig.transFigure))
fig.add_artist(Line2D([fx(SW / 2 + 0.18), fx(SW / 2 + 3.4)], [fy(oy), fy(oy)], color=INK2, lw=0.7, transform=fig.transFigure))
fig.add_artist(MPoly([[fx(SW / 2), fy(oy + 0.07)], [fx(SW / 2 + 0.09), fy(oy)], [fx(SW / 2), fy(oy - 0.07)], [fx(SW / 2 - 0.09), fy(oy)]],
                     closed=True, fc=ACC, ec='none', transform=fig.transFigure))
fig.text(fx(SW / 2), fy(oy - 0.17), 'The silver mines of Kongsberg Sølvverk, the old Bergstaden, and the forests of Numedal  ·  Buskerud, Norway',
         fontproperties=COR_M, fontsize=13, color=INK2, ha='center', va='top')
fig.text(fx(SW / 2), fy(oy - 0.47), '1623 – 1958  ·  about 1 350 tonnes of silver  ·  Kongens gruve, 1 068 m deep',
         fontproperties=COR_SB, fontsize=12, color=INK, ha='center', va='top')

# outer neatlines
for o, lw in [(0.42, 2.6), (0.55, 0.7)]:
    fig.add_artist(Rectangle((fx(o), fy(o)), fx(SW - 2 * o), fy(SH - 2 * o), fill=False, ec=INK, lw=lw, transform=fig.transFigure, zorder=30))

# ---------------------------------------------------------------- bottom band: section + legend + sources
BAND_TOP = MY - 0.55
BAND_Y = 1.30
if SECTION:
    import importlib; sec = importlib.import_module('06_section')
    sec.draw(fig, dict(SW=SW, SH=SH, x=MX, y=BAND_Y, w=11.9, h=BAND_TOP - BAND_Y), dtm_full, tr, mines,
             fonts=dict(CIN_SB=CIN_SB, COR_M=COR_M, COR_SB=COR_SB, COR_IM=COR_IM, COR_ISB=COR_ISB, SYM=SYM),
             pal=dict(INK=INK, INK2=INK2, ACC=ACC, ACC_D=ACC_D, HALO=HALO, PAPER=PAPER, WATER_T=WATER_T))
import importlib; leg = importlib.import_module('07_legend')
leg.draw(fig, dict(SW=SW, SH=SH, x=MX + (12.25 if SECTION else 0), y=BAND_Y, w=MW - (12.25 if SECTION else 0), h=BAND_TOP - BAND_Y), HAB,
         fonts=dict(CIN_SB=CIN_SB, CIN_M=CIN_M, COR_M=COR_M, COR_SB=COR_SB, COR_B=COR_B, COR_IM=COR_IM, COR_ISB=COR_ISB, SYM=SYM),
         pal=dict(INK=INK, INK2=INK2, ACC=ACC, ACC_D=ACC_D, HALO=HALO, PAPER=PAPER, WATER_L=WATER_L, WATER_T=WATER_T, ROAD=ROAD, PEAK_S=PEAK_S))

# sources & credit across the foot
SRC = [('Terrain:', 'Kartverket, Nasjonal høydemodell (NHM) lidar DTM & DOM, 2 m. Canopy height = DOM − DTM.  '),
       ('Habitat:', 'NIBIO SR16 Skogressurskart, tree species (16 m); Kartverket N50 Kartdata arealdekke; young forest from lidar canopy < ~3 m.  '),
       ('Mines:', 'NGU Mineralressurser (malmregistrering & malmprovins, silver), fact sheets for depths and dates.  '),
       ('Names, roads, water, buildings:', 'Kartverket SSR Stedsnavn, N50 Kartdata; Matrikkelen bygningspunkt (incl. pre-1900 building flag).')]
from matplotlib.offsetbox import TextArea, HPacker, VPacker, AnnotationBbox
def run(lead, body):
    return HPacker(children=[TextArea(lead + ' ', textprops=dict(fontproperties=COR_B, fontsize=8.2, color=INK)),
                             TextArea(body, textprops=dict(fontproperties=COR_M, fontsize=8.2, color=INK2))], pad=0, sep=0)
line1 = HPacker(children=[run(*SRC[0]), run(*SRC[1])], pad=0, sep=2)
line2 = HPacker(children=[run(*SRC[2]), run(*SRC[3])], pad=0, sep=2)
vp = VPacker(children=[line1, line2], pad=0, sep=3, align='left')
fig.add_artist(AnnotationBbox(vp, (fx(MX), fy(1.13)), xycoords='figure fraction', box_alignment=(0, 1), frameon=False))
fig.text(fx(MX + MW), fy(0.72), 'Projection: ETRS89 / UTM zone 32N  ·  hillshade az 315°, multidirectional  ·  Map by Peter Caprio  ·  Built with Claude Code for Devin “Sporty” Repka',
         fontproperties=COR_IM, fontsize=8.2, color=INK2, ha='right', va='bottom')

# ---------------------------------------------------------------- QA + save
print('unlabelled:', len(unlabelled), unlabelled)
rep = map_qa.audit(fig, map_ax=ax, profile='poster')
print(rep.summary())
tag = f'kongsberg_22x28_{DPI}dpi'
if not rep.ok: map_qa.save_overlay(fig, rep, f'{OUT}/qa_overlay_{DPI}.png')
fig.savefig(f'{OUT}/{tag}.png', dpi=DPI, facecolor=PAPER)
if DPI >= 300:
    from PIL import Image; Image.MAX_IMAGE_PIXELS = None
    Image.open(f'{OUT}/{tag}.png').convert('RGB').save(f'{OUT}/{tag}.jpg', quality=93, dpi=(DPI, DPI))
print('saved', tag)
