"""Legend (habitat + map key) and sources for the bottom band."""
import numpy as np
from matplotlib.patches import Rectangle, Polygon as MPoly
from matplotlib.lines import Line2D
from matplotlib import patheffects as pe
import matplotlib

HAB_ROWS = [('gran', 'Granskog', 'Norway spruce forest'), ('furu', 'Furuskog', 'Scots pine forest'),
            ('lauv', 'Lauvskog', 'birch, aspen & alder'), ('ung', 'Ungskog og hogstflater', 'young forest & clearings'),
            ('myr', 'Myr', 'bog & mire'), ('dyrk', 'Dyrket mark', 'farmland'),
            ('apen', 'Åpen mark og berg', 'open ground & bare rock'), ('by', 'Tettsted', 'built-up area'),
            ('vann', 'Vann og elv', 'lakes & rivers')]


def draw(fig, box, HAB, fonts, pal):
    SW, SH = box['SW'], box['SH']
    f = fonts; INK, INK2 = pal['INK'], pal['INK2']
    def X(x): return x / SW
    def Y(y): return y / SH
    top = box['y'] + box['h']
    colw = box['w'] / 2
    # --- habitat column
    x0 = box['x']
    fig.text(X(x0), Y(top), 'LANDSKAP', fontproperties=f['CIN_SB'], fontsize=12, color=INK, ha='left', va='top')
    fig.text(X(x0), Y(top - 0.24), 'Habitat & land cover', fontproperties=f['COR_IM'], fontsize=8.4, color=INK2, ha='left', va='top')
    y = top - 0.55; dy = 0.30
    for k, no, en in HAB_ROWS:
        fig.add_artist(Rectangle((X(x0), Y(y - 0.19)), X(0.38), Y(0.21), fc=HAB[k], ec=INK, lw=0.35, transform=fig.transFigure))
        if k == 'myr':
            for j in range(3):
                yy = y - 0.15 + j * 0.065
                fig.add_artist(Line2D([X(x0 + 0.06 + (j % 2) * 0.08), X(x0 + 0.14 + (j % 2) * 0.08)], [Y(yy), Y(yy)], color='#5E6B4E', lw=0.6, transform=fig.transFigure))
                fig.add_artist(Line2D([X(x0 + 0.22 + (j % 2) * 0.05), X(x0 + 0.29 + (j % 2) * 0.05)], [Y(yy), Y(yy)], color='#5E6B4E', lw=0.6, transform=fig.transFigure))
        fig.text(X(x0 + 0.5), Y(y - 0.085), no, fontproperties=f['COR_SB'], fontsize=9.2, color=INK, ha='left', va='center')
        fig.text(X(x0 + 0.5 + 0.02 + len(no) * 0.0), Y(y - 0.085), '', fontsize=1)
        fig.text(X(x0 + 0.5), Y(y - 0.24), en, fontproperties=f['COR_IM'], fontsize=7.6, color=INK2, ha='left', va='center')
        y -= dy + 0.05
    # --- map key column
    x1 = box['x'] + colw + 0.1
    fig.text(X(x1), Y(top), 'SØLVVERKET', fontproperties=f['CIN_SB'], fontsize=12, color=INK, ha='left', va='top')
    fig.text(X(x1), Y(top - 0.24), 'The silver works & map key', fontproperties=f['COR_IM'], fontsize=8.4, color=INK2, ha='left', va='top')
    y = top - 0.62; dy = 0.30
    ACC, ACC_D, HALO = pal['ACC'], pal['ACC_D'], pal['HALO']
    sx = x1 + 0.19
    def row(sym, no, en):
        nonlocal y
        sym(sx, y)
        fig.text(X(x1 + 0.5), Y(y), no, fontproperties=f['COR_SB'], fontsize=9.2, color=INK, ha='left', va='center')
        if en:
            fig.text(X(x1 + 0.5), Y(y - 0.15), en, fontproperties=f['COR_IM'], fontsize=7.6, color=INK2, ha='left', va='center')
        y -= dy + (0.05 if en else -0.02)
    T = fig.transFigure
    row(lambda a, b: fig.text(X(a), Y(b), '\u2692', fontproperties=f['SYM'], fontsize=10, color=ACC_D, ha='center', va='center'),
        'Gruve / grube', 'silver mine (gruve: Norwegian, grube: German)')
    row(lambda a, b: fig.add_artist(Line2D([X(a)], [Y(b)], marker=matplotlib.markers.MarkerStyle('o', fillstyle='left'), ms=7,
                                           mfc=ACC_D, mec=ACC_D, transform=T)), 'Stoll', 'adit: drainage & haulage tunnel')
    row(lambda a, b: fig.add_artist(Line2D([X(a)], [Y(b)], marker='o', ms=5, mfc='none', mec=ACC_D, mew=0.9, transform=T)),
        'Lichtloch', 'light & air shaft')
    row(lambda a, b: fig.add_artist(Line2D([X(a)], [Y(b)], marker='o', ms=3.6, mfc=ACC, mec=HALO, mew=0.5, transform=T)),
        'Skjerp', 'prospect or trial working')
    def field(a, b):
        fig.add_artist(Rectangle((X(a - 0.19), Y(b - 0.1)), X(0.38), Y(0.2), fc=ACC, alpha=0.08, ec='none', transform=T))
        fig.add_artist(Rectangle((X(a - 0.19), Y(b - 0.1)), X(0.38), Y(0.2), fill=False, ec=ACC, lw=0.8, ls=(0, (1.2, 2.2)), transform=T))
    row(field, 'Malmfelt', 'ore field (Overberget, Underberget)')
    def bld(a, b):
        fig.add_artist(Rectangle((X(a - 0.15), Y(b - 0.04)), X(0.08), Y(0.08), fc='#3B332A', ec='none', transform=T))
        fig.add_artist(Rectangle((X(a + 0.05), Y(b - 0.045)), X(0.09), Y(0.09), fc='#7B4B2C', ec='none', transform=T))
    row(bld, 'Bygning  ·  før 1900', 'building · built before 1900 (SEFRAK)')
    def lines(a, b):
        fig.add_artist(Line2D([X(a - 0.19), X(a + 0.19)], [Y(b + 0.05)] * 2, color=pal['ROAD'], lw=2.5, transform=T))
        fig.add_artist(Line2D([X(a - 0.19), X(a + 0.19)], [Y(b + 0.05)] * 2, color='#E9D9B4', lw=1.4, transform=T))
        fig.add_artist(Line2D([X(a - 0.19), X(a + 0.19)], [Y(b - 0.05)] * 2, color='#2E2A22', lw=1.3, transform=T))
        fig.add_artist(Line2D([X(a - 0.19), X(a + 0.19)], [Y(b - 0.05)] * 2, color=HALO, lw=0.7, ls=(0, (5, 5)), transform=T))
    row(lines, 'Vei  ·  jernbane  ·  sti', 'road · railway · footpath (dashed)')
    def dam(a, b):
        fig.add_artist(Rectangle((X(a - 0.19), Y(b - 0.08)), X(0.38), Y(0.16), fc='#A9C3CA', ec=pal['WATER_L'], lw=0.4, transform=T))
        fig.add_artist(Line2D([X(a + 0.1), X(a + 0.1)], [Y(b - 0.1), Y(b + 0.1)], color='#2F3B40', lw=1.4, transform=T))
    row(dam, 'Dam', 'reservoir; many fed the mines’ water wheels')
    row(lambda a, b: fig.add_artist(Line2D([X(a)], [Y(b)], marker='^', ms=5.5, color=pal['PEAK_S'], mec=HALO, transform=T)),
        'Topp', 'summit, metres above sea level')
