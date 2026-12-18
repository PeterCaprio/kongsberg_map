"""Legend for the bottom band: LANDSKAP (habitat) and SØLVVERKET (silver works & map key),
laid out as four columns across the full width under the map."""
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import matplotlib

HAB_ROWS = [('gran', 'Granskog', 'Norway spruce forest'), ('furu', 'Furuskog', 'Scots pine forest'),
            ('lauv', 'Lauvskog', 'deciduous forest: birch, aspen, alder'), ('ung', 'Ungskog og hogstflater', 'young forest & clearings'),
            ('myr', 'Myr', 'bog & mire'), ('dyrk', 'Dyrket mark', 'farmland'),
            ('apen', 'Åpen mark og berg', 'open ground & bare rock'), ('by', 'Tettsted', 'built-up area'),
            ('vann', 'Vann og elv', 'lakes & rivers')]

NAME_PT, SUB_PT, HEAD_PT, HEADSUB_PT = 11.5, 9.0, 15, 10
SW_W, SW_H = 0.62, 0.34      # swatch (in)
ROW = 0.60                   # row pitch (in)


def draw(fig, box, HAB, fonts, pal):
    SW, SH = box['SW'], box['SH']
    f = fonts; INK, INK2 = pal['INK'], pal['INK2']
    ACC, ACC_D, HALO = pal['ACC'], pal['ACC_D'], pal['HALO']
    T = fig.transFigure
    def X(x): return x / SW
    def Y(y): return y / SH
    top = box['y'] + box['h']
    gutter = 0.55
    colw = (box['w'] - 3 * gutter) / 4
    cols = [box['x'] + i * (colw + gutter) for i in range(4)]
    body_top = top - 0.95

    def head(x, title, sub):
        fig.text(X(x), Y(top), title, fontproperties=f['CIN_SB'], fontsize=HEAD_PT, color=INK, ha='left', va='top')
        fig.text(X(x), Y(top - 0.33), sub, fontproperties=f['COR_IM'], fontsize=HEADSUB_PT, color=INK2, ha='left', va='top')
    head(cols[0], 'LANDSKAP', 'Habitat & land cover')
    head(cols[2], 'SØLVVERKET', 'The silver works & map key')
    # thin rule between the two halves
    xm = cols[2] - gutter / 2
    fig.add_artist(Line2D([X(xm), X(xm)], [Y(box['y'] + 0.15), Y(top)], color=INK2, lw=0.5, alpha=0.5, transform=T))

    def text_pair(x, y, no, en):
        fig.text(X(x), Y(y + 0.06), no, fontproperties=f['COR_SB'], fontsize=NAME_PT, color=INK, ha='left', va='bottom')
        if en:
            fig.text(X(x), Y(y + 0.02), en, fontproperties=f['COR_IM'], fontsize=SUB_PT, color=INK2, ha='left', va='top')

    # ---- habitat: 5 + 4 rows
    for i, (k, no, en) in enumerate(HAB_ROWS):
        c = 0 if i < 5 else 1; j = i if i < 5 else i - 5
        x, y = cols[c], body_top - j * ROW          # y = row centre line
        fig.add_artist(Rectangle((X(x), Y(y - SW_H / 2)), X(SW_W), Y(SW_H), fc=HAB[k], ec=INK, lw=0.4, transform=T))
        if k == 'myr':
            for r in range(3):
                yy = y - SW_H / 2 + 0.07 + r * 0.1; o = (r % 2) * 0.1
                for a in (0.07, 0.33):
                    fig.add_artist(Line2D([X(x + a + o), X(x + a + o + 0.12)], [Y(yy)] * 2, color='#5E6B4E', lw=0.8, transform=T))
        text_pair(x + SW_W + 0.22, y, no, en)

    # ---- key: 5 + 4 rows
    sxo = SW_W / 2
    def sym_mine(x, y): fig.text(X(x), Y(y), '\u2692', fontproperties=f['SYM'], fontsize=13, color=ACC_D, ha='center', va='center')
    def sym_stoll(x, y):
        fig.add_artist(Line2D([X(x)], [Y(y)], marker=matplotlib.markers.MarkerStyle('o', fillstyle='left'), ms=9,
                              mfc=ACC_D, mec=ACC_D, transform=T))
    def sym_licht(x, y): fig.add_artist(Line2D([X(x)], [Y(y)], marker='o', ms=6.5, mfc='none', mec=ACC_D, mew=1.1, transform=T))
    def sym_skjerp(x, y): fig.add_artist(Line2D([X(x)], [Y(y)], marker='o', ms=4.6, mfc=ACC, mec=HALO, mew=0.5, transform=T))
    def sym_field(x, y):
        x0 = x - SW_W / 2
        fig.add_artist(Rectangle((X(x0), Y(y - SW_H / 2)), X(SW_W), Y(SW_H), fc=ACC, alpha=0.08, ec='none', transform=T))
        fig.add_artist(Rectangle((X(x0), Y(y - SW_H / 2)), X(SW_W), Y(SW_H), fill=False, ec=ACC, lw=0.9, ls=(0, (1.2, 2.2)), transform=T))
    def sym_bld(x, y):
        fig.add_artist(Rectangle((X(x - 0.2), Y(y - 0.06)), X(0.12), Y(0.12), fc='#3B332A', ec='none', transform=T))
        fig.add_artist(Rectangle((X(x + 0.07), Y(y - 0.065)), X(0.13), Y(0.13), fc='#7B4B2C', ec='none', transform=T))
    def sym_lines(x, y):
        x0, x1 = x - SW_W / 2, x + SW_W / 2
        fig.add_artist(Line2D([X(x0), X(x1)], [Y(y + 0.1)] * 2, color=pal['ROAD'], lw=2.5, transform=T))
        fig.add_artist(Line2D([X(x0), X(x1)], [Y(y + 0.1)] * 2, color='#E9D9B4', lw=1.4, transform=T))
        fig.add_artist(Line2D([X(x0), X(x1)], [Y(y)] * 2, color='#2E2A22', lw=1.3, transform=T))
        fig.add_artist(Line2D([X(x0), X(x1)], [Y(y)] * 2, color=HALO, lw=0.7, ls=(0, (5, 5)), transform=T))
        fig.add_artist(Line2D([X(x0), X(x1)], [Y(y - 0.1)] * 2, color=pal['ROAD'], lw=0.6, ls=(0, (2, 1.6)), transform=T))
    def sym_dam(x, y):
        x0 = x - SW_W / 2
        fig.add_artist(Rectangle((X(x0), Y(y - SW_H / 2)), X(SW_W), Y(SW_H), fc='#A9C3CA', ec=pal['WATER_L'], lw=0.4, transform=T))
        fig.add_artist(Line2D([X(x + 0.16)] * 2, [Y(y - SW_H / 2 - 0.03), Y(y + SW_H / 2 + 0.03)], color='#2F3B40', lw=1.6, transform=T))
    def sym_peak(x, y): fig.add_artist(Line2D([X(x)], [Y(y)], marker='^', ms=7, color=pal['PEAK_S'], mec=HALO, transform=T))
    KEY = [(sym_mine, 'Gruve / grube', 'silver mine (gruve Norwegian, grube German)'),
           (sym_stoll, 'Stoll', 'adit: drainage & haulage tunnel'),
           (sym_licht, 'Lichtloch', 'light & air shaft'),
           (sym_skjerp, 'Skjerp', 'prospect or trial working'),
           (sym_field, 'Malmfelt', 'ore field: Overberget, Underberget'),
           (sym_bld, 'Bygning  ·  før 1900', 'building  ·  built before 1900'),
           (sym_lines, 'Vei  ·  jernbane  ·  sti', 'road  ·  railway  ·  footpath'),
           (sym_dam, 'Dam', 'dam & reservoir'),
           (sym_peak, 'Topp', 'summit, metres above sea level')]
    for i, (fn, no, en) in enumerate(KEY):
        c = 2 if i < 5 else 3; j = i if i < 5 else i - 5
        x, y = cols[c], body_top - j * ROW
        fn(x + sxo, y)
        text_pair(x + SW_W + 0.22, y, no, en)
