"""Automatic label and typography checks for matplotlib maps.

Run this before showing any render. It finds problems you would otherwise have to
spot by eye on a 7200 px image:

  * text that overlaps other text (anywhere on the sheet, map or legend)
  * on-map text that runs past the map frame or is clipped
  * on-map labels that are too small to print or so large they bury the terrain
  * how much of the map face is covered by label boxes
  * leader lines (gid='leader') that cross each other or cross a label
  * labels that sit on top of point symbols (markers) of other features

Use from inside the map script, right before savefig:

    sys.path.insert(0, '<skill>/scripts'); import map_qa
    rep = map_qa.audit(fig, map_ax=ax, profile='poster')
    map_qa.save_overlay(fig, rep, 'output/qa_overlay.png')   # optional: red boxes on problems
    rep.raise_if_failed()                                    # or just read rep.summary()

Tag artists to help the audit:
    gid='leader'      leader lines (Line2D)
    gid='area'        large spaced area/region labels (allowed bigger sizes, lower alpha)
    gid='title'       title block text on the map face (excluded from size limits)
    gid='qa-skip'     anything that is meant to overlap (e.g. a drop-cap pair)
    gid='label:<text>' glyphs drawn as PathPatch / TextPath (text-on-path river and road names).
                      Give every glyph of one name the same gid; they are audited as one label
                      per glyph, sized by fontsize given in qa_size (see add_path_label).

Thresholds are in points at the FINAL sheet size, so they hold at any dpi.
"""
from __future__ import annotations
import itertools
from dataclasses import dataclass, field

import numpy as np

# min / max on-map label size (pt) and allowed label coverage of the map face, by product type
PROFILES = {
    #               min_pt  max_pt  max_area_pt  max_cover
    'poster':      (6.0,    14.0,   18.0,        0.07),   # 18x24 .. 24x36 wall maps read at 0.5-1.5 m
    'letter':      (5.5,    10.0,   13.0,        0.08),   # 8.5x11 / A4 / book page
    'art':         (5.0,    16.0,   40.0,        0.05),   # minimal / decorative: little text, can be large if deliberate
    'screen':      (7.0,    14.0,   20.0,        0.08),   # PNG for screens (pt = px*0.75 at 96 dpi)
}


@dataclass
class Report:
    overlaps: list = field(default_factory=list)       # (text_a, text_b, overlap_px2)
    out_of_frame: list = field(default_factory=list)   # text strings
    too_small: list = field(default_factory=list)      # (text, pt)
    too_large: list = field(default_factory=list)      # (text, pt)
    on_markers: list = field(default_factory=list)     # (text, marker xy display)
    leader_cross: list = field(default_factory=list)   # (i, j) or (i, text)
    cover: float = 0.0
    max_cover: float = 0.0
    sizes: dict = field(default_factory=dict)          # pt -> count, on-map labels
    boxes: dict = field(default_factory=dict)          # id(text) -> bbox, for overlays
    bad_ids: set = field(default_factory=set)

    @property
    def ok(self):
        return not (self.overlaps or self.out_of_frame or self.too_small or self.too_large
                    or self.leader_cross or self.cover > self.max_cover)

    def summary(self, limit=25):
        L = [f"map_qa: {'PASS' if self.ok else 'FAIL'}"]
        def sec(title, rows):
            if rows:
                L.append(f"  {title}: {len(rows)}")
                for r in rows[:limit]: L.append('    - ' + ' | '.join(str(x) for x in r))
                if len(rows) > limit: L.append(f'    ... {len(rows) - limit} more')
        sec('TEXT OVERLAPS', self.overlaps)
        sec('OUTSIDE MAP FRAME', [(t,) for t in self.out_of_frame])
        sec('TOO SMALL (pt)', self.too_small)
        sec('TOO LARGE for map face (pt)', self.too_large)
        sec('LEADER CROSSINGS', self.leader_cross)
        sec('LABEL COVERS A POINT SYMBOL (check)', self.on_markers)
        L.append(f"  label coverage of map face: {self.cover:.1%} (limit {self.max_cover:.0%})"
                 + ('  <-- too much text, the landscape is getting buried' if self.cover > self.max_cover else ''))
        L.append('  on-map sizes (pt: count): ' + ', '.join(f'{k:g}: {v}' for k, v in sorted(self.sizes.items())))
        return '\n'.join(L)

    def raise_if_failed(self):
        print(self.summary())
        if not self.ok:
            raise SystemExit('map_qa failed: fix the issues above before showing this render')


def _visible_texts(fig):
    out = []
    for t in fig.findobj(match=lambda a: a.__class__.__name__ in ('Text', 'Annotation')):
        if not t.get_visible() or not t.get_text().strip() or t.get_gid() == 'qa-skip':
            continue
        if t.get_alpha() is not None and t.get_alpha() < 0.05:
            continue
        out.append(t)
    for pa in fig.findobj(match=lambda a: (a.get_gid() or '').startswith('label:') and hasattr(a, 'get_path')):
        if pa.get_visible(): out.append(_PathLabel(pa))
    return out


class _PathLabel:
    """Stand-in for a glyph drawn as a patch, so curved labels are audited like text."""
    def __init__(self, patch):
        self.p = patch; self.axes = patch.axes
        self._s = patch.get_gid()[6:]
        self._size = getattr(patch, 'qa_size', 9.0)
    def get_text(self): return self._s
    def get_gid(self): return None
    def get_fontsize(self): return self._size
    def get_window_extent(self, ren): return self.p.get_window_extent(ren)


def add_path_label(patch, text, size_pt):
    """Mark a glyph patch (from text_on_path) so audit() sees it."""
    patch.set_gid('label:' + text); patch.qa_size = size_pt
    return patch


def _bbox(t, ren, shrink_px):
    b = t.get_window_extent(ren)
    # shrink a little: font bounding boxes include side bearings and line gap, which would flag
    # labels that visually just kiss. shrink_px <= 0 makes the test stricter instead.
    return (b.x0 + shrink_px, b.y0 + shrink_px, b.x1 - shrink_px, b.y1 - shrink_px)


def _inter(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if (w > 0 and h > 0) else 0.0


def _seg_cross(p1, p2, p3, p4):
    def o(a, b, c): return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return o(p1, p2, p3) != o(p1, p2, p4) and o(p3, p4, p1) != o(p3, p4, p2)


def _seg_box(p, q, b):
    if any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for x, y in (p, q)): return True
    corners = [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]
    return any(_seg_cross(p, q, corners[i], corners[(i + 1) % 4]) for i in range(4))


def audit(fig, map_ax=None, profile='poster', min_pt=None, max_pt=None, max_area_pt=None,
          max_cover=None, shrink_pt=0.4, check_markers=True):
    """Audit every visible text artist on the figure. map_ax is the axes that holds the map face."""
    p = PROFILES[profile]
    min_pt = p[0] if min_pt is None else min_pt
    max_pt = p[1] if max_pt is None else max_pt
    max_area_pt = p[2] if max_area_pt is None else max_area_pt
    max_cover = p[3] if max_cover is None else max_cover

    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    dpi = fig.dpi
    shrink_px = shrink_pt / 72.0 * dpi
    rep = Report(max_cover=max_cover)

    texts = _visible_texts(fig)
    boxes = [_bbox(t, ren, shrink_px) for t in texts]
    for t, b in zip(texts, boxes): rep.boxes[id(t)] = b

    # 1. overlaps, everywhere on the sheet (sweep on x to keep it fast)
    order = sorted(range(len(texts)), key=lambda i: boxes[i][0])
    active = []
    for i in order:
        bi = boxes[i]
        active = [j for j in active if boxes[j][2] > bi[0]]
        for j in active:
            if isinstance(texts[i], _PathLabel) and isinstance(texts[j], _PathLabel) and texts[i]._s == texts[j]._s: continue
            a = _inter(bi, boxes[j])
            if a > 0:
                rep.overlaps.append((repr(texts[j].get_text()[:40]), repr(texts[i].get_text()[:40]), f'{a / (dpi / 72) ** 2:.1f} pt²'))
                rep.bad_ids.update((id(texts[i]), id(texts[j])))
        active.append(i)

    if map_ax is not None:
        fb = map_ax.get_window_extent(ren)
        frame = (fb.x0, fb.y0, fb.x1, fb.y1)
        on_map = [(t, b) for t, b in zip(texts, boxes) if t.axes is map_ax]
        # 2. frame
        for t, b in on_map:
            if b[0] < frame[0] or b[1] < frame[1] or b[2] > frame[2] or b[3] > frame[3]:
                if t.get_gid() != 'title':
                    rep.out_of_frame.append(repr(t.get_text()[:40])); rep.bad_ids.add(id(t))
        # 3. sizes
        for t, b in on_map:
            if t.get_gid() == 'title': continue
            s = round(float(t.get_fontsize()), 1)
            rep.sizes[s] = rep.sizes.get(s, 0) + 1
            lim = max_area_pt if t.get_gid() == 'area' else max_pt
            if s < min_pt: rep.too_small.append((repr(t.get_text()[:40]), s)); rep.bad_ids.add(id(t))
            elif s > lim: rep.too_large.append((repr(t.get_text()[:40]), f'{s} > {lim}')); rep.bad_ids.add(id(t))
        # 4. coverage: union area of label boxes on the map face, rasterised on a coarse grid
        W, H = int(frame[2] - frame[0]), int(frame[3] - frame[1])
        k = max(1, int(dpi / 50))
        grid = np.zeros((H // k + 1, W // k + 1), bool)
        for t, b in on_map:
            if t.get_gid() in ('area', 'title'): continue       # big faint area names do not count as clutter
            x0 = int((b[0] - frame[0]) / k); x1 = int((b[2] - frame[0]) / k)
            y0 = int((b[1] - frame[1]) / k); y1 = int((b[3] - frame[1]) / k)
            grid[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
        rep.cover = float(grid.mean()) if grid.size else 0.0

        # 5. leaders
        leaders = []
        for ln in map_ax.get_lines():
            if ln.get_gid() == 'leader' and ln.get_visible():
                xy = map_ax.transData.transform(np.c_[ln.get_xdata(), ln.get_ydata()])
                leaders.append((xy[0], xy[-1]))
        for (i, a), (j, b) in itertools.combinations(enumerate(leaders), 2):
            if _seg_cross(a[0], a[1], b[0], b[1]): rep.leader_cross.append((f'leader {i}', f'leader {j}', 'cross'))
        for i, (p0, p1) in enumerate(leaders):
            for t, b in on_map:
                # a leader may touch its own label at the end; test with the endpoint pulled back 3 px
                d = np.asarray(p1) - np.asarray(p0); L = np.hypot(*d)
                if L < 6: continue
                q1 = np.asarray(p1) - d / L * 3; q0 = np.asarray(p0) + d / L * 3
                if _seg_box(q0, q1, b):
                    rep.leader_cross.append((f'leader {i}', repr(t.get_text()[:40]), 'runs through label')); rep.bad_ids.add(id(t))

        # 6. labels sitting on point symbols (advisory: a label sitting on its own anchor is still wrong)
        if check_markers:
            pts = []
            for ln in map_ax.get_lines():
                if ln.get_marker() not in (None, '', 'None', ' ') and ln.get_linestyle() in ('None', '', ' ') and ln.get_visible():
                    pts += list(map_ax.transData.transform(np.c_[ln.get_xdata(), ln.get_ydata()]))
            for t, b in on_map:
                if t.get_gid() in ('area', 'title'): continue
                for x, y in pts:
                    if b[0] + 2 < x < b[2] - 2 and b[1] + 2 < y < b[3] - 2:
                        rep.on_markers.append((repr(t.get_text()[:40]), f'({x:.0f},{y:.0f}) px')); break
    return rep


def save_overlay(fig, rep, path, scale=0.5):
    """Write a copy of the render with problem labels boxed in red and the rest in faint blue."""
    from PIL import Image, ImageDraw
    fig.canvas.draw()
    img = Image.frombuffer('RGBA', fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert('RGB')
    H = img.size[1]
    d = ImageDraw.Draw(img)
    for k, b in rep.boxes.items():
        bad = k in rep.bad_ids
        d.rectangle([b[0], H - b[3], b[2], H - b[1]], outline=(220, 0, 0) if bad else (80, 120, 255), width=4 if bad else 1)
    if scale != 1: img = img.resize((int(img.size[0] * scale), int(img.size[1] * scale)))
    img.save(path)
    return path


if __name__ == '__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(8, 10), dpi=100)
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8]); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.plot([5], [5], marker='^', ls='None')
    ax.text(5, 5, 'Sits on peak', fontsize=9, ha='center', va='center')
    from matplotlib.textpath import TextPath; from matplotlib.patches import PathPatch
    add_path_label(ax.add_patch(PathPatch(TextPath((2.1, 1.95), 'K', size=0.4))), 'Kings River', 9)
    ax.text(2, 2, 'Alpha Grove', fontsize=9); ax.text(2.3, 2.05, 'Beta Grove', fontsize=9)
    ax.text(9.6, 8, 'Runs off the edge', fontsize=9)
    ax.text(5, 8, 'HUGE', fontsize=30)
    ax.text(5, 9.3, 'tiny', fontsize=4)
    ax.plot([1, 4], [6, 6], gid='leader'); ax.plot([2, 2], [5, 7], gid='leader')
    r = audit(fig, ax, profile='letter'); print(r.summary())
