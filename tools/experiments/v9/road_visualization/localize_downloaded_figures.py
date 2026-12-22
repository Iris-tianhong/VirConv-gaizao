"""Localize downloaded scientific charts; keep source PNGs and numeric files intact.

CSV charts are redrawn from data. For point-cloud charts without local raw scans,
only their annotation regions are relabeled; point and surface pixels are reused.
"""

import argparse
import difflib
import json
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .chinese_labels import LABELS, chinese
from .geometry_analysis import binned_statistics, load_experiment, plot_analysis, pyplot
from .render_cases import save_figure
from .summarize_visualization import read_csv, sha256, truth


FONT_PATH = Path('C:/Windows/Fonts/msyh.ttc')


def normalized(text):
    return re.sub('[^a-z0-9]', '', text.lower())


def replace_label(image, box, text, size=20, vertical=False):
    """Fit Chinese text to the original annotation box, without resizing a plot."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(image.width, x1), min(image.height, y1)
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0:
        return
    if vertical:
        width, height = height, width
    size = min(size, height - 2)
    while size > 7:
        font = ImageFont.truetype(str(FONT_PATH), size)
        tw, th = font.getsize(text)
        if tw <= width - 2 and th <= height:
            break
        size -= 1
    font = ImageFont.truetype(str(FONT_PATH), max(7, size))
    panel = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(panel)
    tw, th = font.getsize(text)
    draw.text(((width - tw) / 2, (height - th) / 2), text, font=font, fill='black')
    if vertical:
        panel = panel.rotate(90, expand=True)
    image.paste(panel, (x0, y0))


def relabel_point_chart(source, target, records):
    image = Image.open(str(source)).convert('RGB')
    width, height = image.size
    kind = source.name
    canonical = list(LABELS) + [
        name + suffix for name in ('Sparse Fit', 'Neighbor', 'R0.5 Guided', 'Nearest N>=4', 'Nearest seed')
        for suffix in (' at holdout y', ' unavailable', ' (unavailable)')]
    # Titles may be split into multiple OCR lines: replace their entire margin.
    titles = {'density.png': (LABELS[next(k for k in LABELS if k.startswith('Fig.1'))], (0, 90, width, 134)),
              'height_profile.png': (LABELS[next(k for k in LABELS if k.startswith('Fig.4'))], (0, 16, width, 60)),
              'surfaces_3d.png': (LABELS[next(k for k in LABELS if k.startswith('Fig.3'))], (0, 5, width, 44)),
              'surfaces_side.png': (LABELS[next(k for k in LABELS if k.startswith('Fig.3'))], (0, 5, width, 44))}
    title, title_box = titles[kind]
    for record in records:
        if kind.startswith('surfaces_'):
            # Oblique axes confuse OCR; localize the known header and legends
            # below, leaving mathematical x/y/z tick labels untouched.
            break
        x, y, w, h = [record[n] for n in ('x', 'y', 'width', 'height')]
        vertical = record['rotation'] == 90
        # Only vertical, thin labels from the rotated pass; ignore false OCR
        # detections in data points, numeric ticks and oblique 3D projections.
        if vertical and (w > 35 or h < 40):
            continue
        if not vertical and h > 35:
            continue
        if y < title_box[3] and y + h > title_box[1]:
            continue
        text = record['text']
        candidate = max(canonical, key=lambda k: difflib.SequenceMatcher(
            None, normalized(text), normalized(k)).ratio())
        score = difflib.SequenceMatcher(None, normalized(text), normalized(candidate)).ratio()
        if score < .81:
            continue
        if len(normalized(candidate)) < 5 and normalized(text) != normalized(candidate):
            continue
        replace_label(image, (x - 2, y - 2, x + w + 2, y + h + 3), chinese(candidate),
                      size=22, vertical=vertical)
    replace_label(image, title_box, title, size=27)
    if kind == 'height_profile.png':
        # A short vertical axis label can be missed by OCR; it is outside the axes.
        replace_label(image, (10, 205, 51, 425), '道路高度 z（米）', size=22, vertical=True)
    if kind.startswith('surfaces_'):
        replace_label(image, title_box, '图3 彩色表面为模型估计；x为前向、y为横向、z为高度（单位米）；显示纵横比不代表等比例长度', size=27)
        case = json.loads((source.parent / 'reconstruction.json').read_text(encoding='utf-8'))
        names = [('sparse_fit', '稀疏点拟合'), ('neighbor', '邻居平面外推'),
                 ('similarity_guided', 'R0.5连续性引导')]
        if case['case']['experiment'] == 'R1-E':
            names += [('nearest_n4_local', '最近局部面（至少4点）'), ('nearest_n20_seed', '最近可靠种子面')]
        panel_width = width / len(names)
        for index, (method, label) in enumerate(names):
            if case['coefficients'].get(method) is None:
                label += '（不可用）'
            replace_label(image, (panel_width * index + 8, 43, panel_width * (index + 1) - 8, 82), label, size=27)
        # Legend OCR sometimes misses the third line or reads 'road' as 'mad'.
        anchors = [(r['x'], r['y']) for r in records if r['rotation'] == 0
                   and normalized(r['text']) == 'originallidarcontext']
        if len(names) == 5:
            # These five-panel exports share the same upper-right legend layout.
            # OCR misses tiny legends, so use the checked full-resolution layout.
            anchors = [(596 + 795.25 * index, 89) for index in range(5)]
        for x, y in anchors:
            for line, label in enumerate(('原始雷达背景点', '保留道路测量点', '隐藏测量点')):
                replace_label(image, (x - 2, y - 2 + line * 20, x + 152, y + 18 + line * 20), label, size=14)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(str(target))


def redraw_geometry(source, target):
    plt = pyplot()
    case = json.loads((source.parent / 'reconstruction.json').read_text(encoding='utf-8'))['case']
    rows = read_csv(source.parent / 'geometry_consistency.csv')
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    kinds = ('reliable_source_source', 'chain_source_source', 'target_neighbor_retained_only')
    fields = ('angle_deg', 'boundary_gap_m', 'rmse_m', 'slope_change')
    for index, kind in enumerate(kinds):
        values = [r for r in rows if r.get('pair_type') == kind and int(r['patch_y']) == int(case['patch_y'])]
        for ax, field in zip(axes.ravel(), fields):
            ax.plot([5 + float(r['patch_x']) * 5 for r in values], [float(r[field]) for r in values],
                    '.-', color=('tab:blue', 'tab:orange', 'tab:green')[index],
                    label=chinese(kind) + ('（不可用）' if not values else ''))
            ax.set_xlabel(chinese('Shared boundary x (m)')); ax.set_ylabel(chinese(field))
            ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.suptitle(chinese('Fig.2 Geometry consistency (selected lateral band; target uses retained points only)'))
    target.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, target, plt)


def redraw_selected(source, target):
    rows = read_csv(source.parent / 'reconstruction_checks.csv')
    plt = pyplot(); fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method in sorted(set(r['method'] for r in rows)):
        for ax, field in zip(axes, ('source_target_distance_m', 'chain_length_patches')):
            values = [r for r in rows if r['method'] == method and truth(r['valid']) and r[field]]
            ax.scatter([float(r[field]) for r in values], [float(r['absolute_error_m']) for r in values], label=chinese(method))
    for ax, label in zip(axes, ('Immediate source-target gap (m)', 'Cumulative patches from first seed')):
        ax.set_xlabel(chinese(label)); ax.set_ylabel(chinese('Selected fold absolute error (m)'))
        ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.suptitle(chinese('Fig.6 Selected illustrative folds only; NOT population chain-error statistics'))
    target.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, target, plt)


def localize(root):
    output = root / 'chinese'
    if output.exists():
        raise FileExistsError('use a fresh chinese output folder: %s' % output)
    positions = json.loads((root / 'chart_label_positions.json').read_text(encoding='utf-8-sig'))
    records = defaultdict(list)
    for record in positions:
        records[str(Path(record['path']).absolute()).lower()].append(record)
    sources = sorted(root.rglob('*.png'))
    original_hashes = {str(p.relative_to(root)): sha256(p) for p in sources}
    for name in ('analysis', 'analysis_verified'):
        if not (root / name).is_dir():
            continue
        patches, summaries = [], {}
        for experiment, directory in [('R1', root.parent / 'road_completion_r1_holdout' / 'frame100'),
                                      ('R1-E', root.parent / 'road_completion_r1_extreme' / 'frame100')]:
            p, _, s = load_experiment(directory, experiment)
            patches.extend(p); summaries[experiment] = s
        directory = output / name; directory.mkdir(parents=True)
        plot_analysis(directory, patches, binned_statistics(patches), summaries)
    for source in sources:
        target = output / source.relative_to(root)
        if source.parent.name in ('analysis', 'analysis_verified'):
            continue
        if source.name == 'geometry_consistency.png':
            redraw_geometry(source, target)
        elif source.name == 'selected_propagation_error.png':
            redraw_selected(source, target)
        else:
            relabel_point_chart(source, target, records[str(source.absolute()).lower()])
    if any(sha256(root / name) != digest for name, digest in original_hashes.items()):
        raise ValueError('an original image was modified')
    manifest = {'image_count': len(sources), 'original_images_unchanged': True,
                'original_sha256': original_hashes,
                'note': 'CSV charts redrawn; point-cloud chart annotation regions relabeled without raw scan reconstruction.'}
    (output / 'localization.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Chinese charts: %d; original images unchanged; output=%s' % (len(sources), output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('output/v9/road_visualization'))
    args = parser.parse_args()
    localize(args.root)


if __name__ == '__main__':
    main()
