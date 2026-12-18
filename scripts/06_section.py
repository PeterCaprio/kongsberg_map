"""True-scale cross-section: Jonsknuten -> Kongens gruve -> Saggrenda (Christian VII stoll portal).

Depths are from NGU's Kongens gruve fact sheet (objid 6125): mine field worked down to 1068 m;
Fredriksstoll reaches the mines at ca. 230 m depth (finished 1822), Christiansstoll at ca. 340 m (1855).
Surface profile sampled from the Kartverket 2 m DTM. Depth bands are 100 m elevation steps.
"""
import numpy as np
from shapely.geometry import LineString, Point
from matplotlib.patches import Polygon as MPoly, Rectangle
from matplotlib import patheffects as pe
from matplotlib.lines import Line2D


def draw(fig, box, dtm, tr, mines, fonts, pal):
    SW, SH = box['SW'], box['SH']
    m = {r['name']: r for _, r in mines.iterrows()}
    import geopandas as gpd
    N = gpd.read_file('data/proc/names.gpkg')
    jk = N[N['name'] == 'Jonsknuten'].iloc[0].geometry
    # summit of Jonsknuten from DTM
    r0, c0 = rasterio_index(tr, jk.x, jk.y); k = 130
    sub = dtm[r0 - k:r0 + k, c0 - k:c0 + k]; i = np.unravel_index(np.nanargmax(sub), sub.shape)
    jx, jy = tr * (c0 - k + i[1] + .5, r0 - k + i[0] + .5)
    kg = m['Kongens gruve']; ps = m['Christian VII stoll']; fs = m['Fredriks stoll']
    # extend a little beyond the summit (west) and beyond the portal (south-east, down the valley)
    p_w = (jx - (kg.x - jx) * 0.08, jy - (kg.y - jy) * 0.08)
    v = np.array([ps.x - kg.x, ps.y - kg.y]); p_e = (ps.x + v[0] * 0.10, ps.y + v[1] * 0.10)
    line = LineString([p_w, (jx, jy), (kg.x, kg.y), (ps.x, ps.y), p_e])
    d = np.arange(0, line.length, 6.0)
    pts = [line.interpolate(s) for s in d]
    z = np.array([sample(dtm, tr, p.x, p.y) for p in pts])
    from scipy.ndimage import gaussian_filter1d
    z = gaussian_filter1d(z, 1.5)
    dk = line.project(Point(kg.x, kg.y)); dp = line.project(Point(ps.x, ps.y)); dj = line.project(Point(jx, jy))
    dfs = line.project(Point(fs.x, fs.y))
    zk = np.interp(dk, d, z)

    # axes: true scale (1 m horizontal = 1 m vertical)
    zmin, zmax = -620, 1000
    w_in = box['w'] - 0.55
    h_in = w_in * (zmax - zmin) / line.length
    h_in = min(h_in, box['h'] - 0.62)
    w_in = h_in * line.length / (zmax - zmin)
    x0 = box['x'] + 0.55; y0 = box['y'] + (box['h'] - 0.62 - h_in) / 2 + 0.05
    ax = fig.add_axes([x0 / SW, y0 / SH, w_in / SW, h_in / SH])
    ax.set_xlim(0, line.length); ax.set_ylim(zmin, zmax); ax.set_aspect('equal'); ax.axis('off')
    INK, INK2, ACC, ACC_D, HALO, PAPER = (pal[k] for k in ('INK', 'INK2', 'ACC', 'ACC_D', 'HALO', 'PAPER'))
    halo = [pe.withStroke(linewidth=1.8, foreground=PAPER, alpha=0.85)]

    # rock: depth bands (like bathymetric tints), darkening with depth below sea level
    bands = np.arange(-600, 1000, 100)
    for lo in bands:
        hi = lo + 100
        t = np.clip((300 - hi) / 900, 0, 1)
        c = np.array([0.80, 0.76, 0.68]) * (1 - t) + np.array([0.50, 0.50, 0.50]) * t
        top = np.minimum(z, hi)
        if np.all(top <= lo): continue
        poly = np.r_[np.c_[d, np.maximum(top, lo)], [[d[-1], lo], [d[0], lo]]]
        ax.add_patch(MPoly(poly, closed=True, fc=c, ec='none', zorder=1))
    # band lines (faint)
    for lv in bands[1:]:
        ax.plot(d, np.where(z > lv, lv, np.nan), color=INK, lw=0.25, alpha=0.25, zorder=2)
    # sea level
    ax.plot([0, line.length], [0, 0], color=pal['WATER_T'], lw=0.7, ls=(0, (4, 2)), zorder=3)
    ax.text(line.length - 40, 18, 'havnivå (sea level)', fontproperties=fonts['COR_IM'], fontsize=7.2,
            color=pal['WATER_T'], ha='right', va='bottom', zorder=6, path_effects=halo)
    # surface
    ax.plot(d, z, color=INK, lw=1.0, zorder=4)

    # shaft & workings of Kongens gruve
    zb = zk - 1068
    ax.add_patch(Rectangle((dk - 9, zb), 18, zk - zb, fc=ACC_D, ec='none', zorder=5))
    # adits (approx. depths per NGU)
    zc = zk - 340; zf = zk - 230
    ax.plot([dp, dk], [np.interp(dp, d, z) - 8, zc], color=ACC, lw=1.3, zorder=5, solid_capstyle='round')
    ax.plot([dfs, dk], [np.interp(dfs, d, z) - 8, zf], color=ACC, lw=1.0, ls=(0, (3, 1.6)), zorder=5)
    # labels
    f = fonts
    ax.text(dk + 150, zb + 15, 'Kongens gruve  ·  1 068 m', fontproperties=f['COR_ISB'], fontsize=9.6, color=ACC_D,
            ha='left', va='bottom', zorder=6, path_effects=halo)
    ax.text(dk + 150, zb - 45, "(the King's Mine, worked 1623–1943)", fontproperties=f['COR_IM'], fontsize=7.6,
            color=ACC_D, ha='left', va='top', zorder=6, path_effects=halo)
    mid = (dk + dp) / 2
    ax.text(mid, (zc + np.interp(dp, d, z)) / 2 - 40, 'Christians stoll  ·  1855  ·  ca. 340 m',
            fontproperties=f['COR_ISB'], fontsize=7.6, color=ACC_D, ha='center', va='top', zorder=6, path_effects=halo)
    ax.text(mid, (zc + np.interp(dp, d, z)) / 2 - 150, '(adit; the mine train runs here today)',
            fontproperties=f['COR_IM'], fontsize=6.8, color=ACC_D, ha='center', va='top', zorder=6, path_effects=halo)
    ax.text((dk + dfs) / 2 + 60, zf + 22, 'Fredriks stoll  ·  1822  ·  ca. 230 m', fontproperties=f['COR_IM'], fontsize=7.0,
            color=ACC_D, ha='center', va='bottom', zorder=6, path_effects=halo)
    zj = np.interp(dj, d, z)
    ax.plot([dj], [zj], marker='v', ms=4.5, color=INK, zorder=6)
    ax.text(dj, zj + 45, 'Jonsknuten  904 m', fontproperties=f['COR_SB'], fontsize=8, color=INK, ha='center', va='bottom', zorder=6)
    ax.text(dp, np.interp(dp, d, z) + 50, 'Saggrenda', fontproperties=f['COR_SB'], fontsize=8, color=INK, ha='center', va='bottom', zorder=6)
    ax.text(dk, zk + 50, 'Overberget', fontproperties=f['COR_IM'], fontsize=7.6, color=INK, ha='center', va='bottom', zorder=6)
    # elevation ticks
    for lv in (-400, 0, 400, 800):
        ax.plot([-60, 0], [lv, lv], color=INK, lw=0.5, clip_on=False)
        ax.text(-90, lv, f'{lv:+d}'.replace('+0', '0').replace('+', '') + ' m', fontproperties=f['COR_M'], fontsize=6.8,
                color=INK2, ha='right', va='center', clip_on=False)
    # heading (above the section, left)
    hx = box['x'] / SW; hy = (box['y'] + box['h']) / SH
    fig.text(hx, hy, 'SNITT GJENNOM OVERBERGET', fontproperties=f['CIN_SB'], fontsize=12, color=INK, ha='left', va='top')
    fig.text(hx, hy - 0.24 / SH, 'Section from Jonsknuten through Kongens gruve to Saggrenda  ·  true scale, no vertical exaggeration'
             '  ·  bands every 100 m; workings simplified to one shaft', fontproperties=f['COR_IM'], fontsize=8.4, color=INK2,
             ha='left', va='top')
    return ax


def rasterio_index(tr, x, y):
    c, r = ~tr * (x, y); return int(r), int(c)


def sample(a, tr, x, y):
    r, c = rasterio_index(tr, x, y); return float(a[r, c])
