"""Tables and retention curves for the paper experiments."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from .io import write

ORDER = ['ALL', 'RANDOM', 'NEAR-1', 'MEAN', 'DIST', 'COVER', 'NEAR', 'EXTRACT']


def per_instance(records):
    """One row per condition and instance; RANDOM is averaged over its seeds."""
    items = defaultdict(list)
    for row in records:
        key = (row['backend'], row['crowd'], row['method'], row['ratio'], row['id'])
        items[key].append(row)
    averaged = []
    for (backend, crowd, method, ratio, identity), values in items.items():
        averaged.append(dict(backend=backend, crowd=crowd, method=method, ratio=ratio, id=identity,
                              score=float(np.mean([v['score'] for v in values])),
                              input_quality=float(np.mean([v['input_quality'] for v in values])),
                              candidate_tokens=float(np.mean([v['candidate_tokens'] for v in values]))))
    return averaged


def intervals(records, draws=10000, seed=424242):
    """Paired bootstrap 95% CIs for the difference from ALL, averaged over settings.

    Each instance is first averaged over all aggregator and crowd settings, and the
    same resampled instances are used for every method and retention level.
    """
    scores = {(r['backend'], r['crowd'], r['method'], r['ratio'], r['id']): r['score']
              for r in per_instance(records)}
    settings = sorted({key[:2] for key in scores})
    identities = sorted({key[4] for key in scores})
    conditions = sorted({key[2:4] for key in scores if key[2] != 'ALL'}, key=str)
    resampled = np.random.default_rng(seed).integers(0, len(identities), size=(draws, len(identities)))
    result = []
    for method, ratio in conditions:
        delta = np.array([np.mean([scores[b, c, method, ratio, i] - scores[b, c, 'ALL', 1.0, i]
                                   for b, c in settings]) for i in identities])
        low, high = np.quantile(delta[resampled].mean(axis=1), [.025, .975])
        result.append(dict(method=method, ratio=ratio, difference=float(delta.mean()),
                            low=float(low), high=float(high)))
    return result


def summarize(records):
    averaged = per_instance(records)
    groups = defaultdict(list)
    for row in averaged:
        groups[row['backend'], row['crowd'], row['method'], row['ratio']].append(row)
    summary = []
    for (backend, crowd, method, ratio), values in groups.items():
        summary.append(dict(backend=backend, crowd=crowd, method=method, ratio=ratio,
                            instances=len(values), score=float(np.mean([v['score'] for v in values])),
                            input_quality=float(np.mean([v['input_quality'] for v in values])),
                            candidate_tokens=float(np.mean([v['candidate_tokens'] for v in values]))))
    return summary


def tables(summary, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'summary.jsonl', summary)
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for backend in ('QWEN', 'DEEPSEEK'):
        lines = ['Method & Human & LLM & Hybrid \\\\', '\\midrule']
        for method in ORDER:
            values = []
            for crowd in ('Human', 'LLM', 'Hybrid'):
                matches = [r for r in summary if r['backend'] == backend and r['crowd'] == crowd
                           and r['method'] == method and r['ratio'] in (.25, 1., None)]
                values.append(f"{matches[0]['score']:.2f}" if len(matches) == 1 else '--')
            lines.append(method + ' & ' + ' & '.join(values) + ' \\\\')
        (output / f'table_{backend.lower()}.tex').write_text('\n'.join(lines) + '\n')
    lines = ['Method & Human & LLM & Hybrid \\\\', '\\midrule']
    for method in ['ALL', 'RANDOM', 'MEAN', 'DIST', 'COVER', 'NEAR']:
        values = []
        for crowd in ('Human', 'LLM', 'Hybrid'):
            matches = [r for r in summary if r['backend'] == 'QWEN' and r['crowd'] == crowd
                       and r['method'] == method and r['ratio'] in (.25, 1.)]
            values.append(f"{matches[0]['input_quality']:.2f}" if len(matches) == 1 else '--')
        lines.append(method + ' & ' + ' & '.join(values) + ' \\\\')
    (output / 'table_inputs.tex').write_text('\n'.join(lines) + '\n')


def plot(summaries, output, confidence=None):
    """Retention curves in the style of the paper figure."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    styles = {'RANDOM': '#6B7280', 'MEAN': '#C8457A', 'DIST': '#C8457A',
              'COVER': '#3A72C4', 'NEAR': '#2E8B57'}
    settings = [(b, c) for b in ('QWEN', 'DEEPSEEK') for c in ('Human', 'LLM', 'Hybrid')]
    plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'pdf.fonttype': 42})
    figure, axes = plt.subplots(1, len(summaries), figsize=(10, 3.2), squeeze=False)
    for axis, (dataset, summary) in zip(axes[0], summaries.items()):
        cells = {(r['backend'], r['crowd'], r['method'], r['ratio']): r for r in summary}
        axis.axhline(0, color='#6B7280', linewidth=.8)
        for number, (method, color) in enumerate(styles.items()):
            interval = {(r['method'], r['ratio']): r for r in (confidence or {}).get(dataset, [])}
            ratios = [(1, .25), (2, .5), (3, .75), (4, 1.)]
            if method == 'NEAR':
                ratios.insert(0, (0, None))
            x, means = [], []
            for position, ratio in ratios:
                name = 'NEAR-1' if ratio is None else 'ALL' if ratio == 1. else method
                values = [cells[b, c, name, ratio]['score'] - cells[b, c, 'ALL', 1.]['score']
                          for b, c in settings]
                mean = float(np.mean(values))
                at = position + (number - 2) * .08 if ratio not in (None, 1.) else position
                x.append(at)
                means.append(mean)
                if ratio == 1.:
                    continue
                # Thin bar: range over settings. Thick bar: 95% CI.
                bars = [(min(values), max(values), to_rgba(color, .3), .6, 3)]
                if (name, ratio) in interval:
                    bound = interval[name, ratio]
                    bars.append((bound['low'], bound['high'], color, 1.8, 2))
                for low, high, shade, width, cap in bars:
                    axis.vlines(at, low, high, color=shade, linewidth=width)
                    axis.plot([at, at], [low, high], linestyle='none', marker='_', color=shade,
                              markersize=2 * cap, markeredgewidth=width)
                if ratio is None:
                    axis.annotate('NEAR-1', (at, mean), xytext=(4, -9), textcoords='offset points',
                                  fontsize=8)
            dashed = method == 'DIST'
            axis.plot(x, means, color=color, linestyle='--' if dashed else '-', marker='o',
                      markersize=3.5, markerfacecolor='white' if dashed else color, linewidth=1.3)
        labels = ['one answer', '25%', '50%', '75%', 'all answers']
        counts = [('NEAR-1', None), ('RANDOM', .25), ('RANDOM', .5), ('RANDOM', .75), ('ALL', 1.)]
        for position, (label, (method, ratio)) in enumerate(zip(labels, counts)):
            # Token counts averaged over the selection methods and settings.
            methods = [method] if method != 'RANDOM' else list(styles)
            tokens = np.mean([cells[b, c, m, ratio]['candidate_tokens']
                              for b, c in settings for m in methods])
            axis.annotate(f'{tokens:.0f}', (position, 0), xycoords=('data', 'axes fraction'),
                          xytext=(0, -20), textcoords='offset points', ha='center',
                          fontsize=7, color='gray')
        axis.annotate('prompt tokens', (4, 0), xycoords=('data', 'axes fraction'), xytext=(14, -20),
                      textcoords='offset points', fontsize=7, color='gray', annotation_clip=False)
        axis.annotate('$r$', (1, 0), xycoords='axes fraction', xytext=(4, -3),
                      textcoords='offset points')
        axis.set_xticks(range(5), labels)
        axis.set_xlim(-.3, 4.3)
        axis.set_title(dataset + (' (ΔCOMET ↑)' if dataset == 'CrowdWSA' else ' (ΔSER ↓, reversed)'),
                       fontsize=9, fontweight='bold')
        if dataset == 'E2E':
            axis.invert_yaxis()
        axis.spines[['top', 'right']].set_visible(False)
        axis.spines[['left', 'bottom']].set_color('#999999')
        axis.tick_params(color='#999999', length=2, labelsize=8)
    handles = [Line2D([], [], color='#6B7280', linewidth=.8, label='ALL')]
    handles += [Line2D([], [], color=color, linestyle='--' if method == 'DIST' else '-', marker='o',
                       markersize=3.5, markerfacecolor='white' if method == 'DIST' else color,
                       label=method) for method, color in styles.items()]
    handles += [Line2D([], [], color='black', linestyle='none', marker='|', markersize=11,
                       markeredgewidth=width, label=label)
                for width, label in [(.6, 'Range over settings'), (1.8, '95% CI')]]
    figure.legend(handles=handles, loc='lower center', ncol=8, frameon=False, fontsize=8)
    figure.tight_layout(rect=(0, .1, 1, 1), w_pad=4)
    figure.savefig(output, bbox_inches='tight')
    plt.close(figure)
