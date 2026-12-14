"""
Programmers: Alex Nguyen and Tommy Snycerski
Class: CPSC 322
Final Project: F1 Podium Prediction
Date: 12/14/2026
Description: Plotting and table helpers for the technical report notebook (matplotlib).
    Charts share one style: a light surface, recessive grid and axes, thin marks, and a
    fixed series color order (blue, orange, aqua, yellow) that was checked for
    color-vision-deficiency separation. Every chart's numbers are also printed as a table.
"""

import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
MUTED = "#b9b8b3"   # de-emphasized marks (e.g. dropped attributes, reference lines)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"] # fixed order, never cycled


def set_style():
    """Sets the shared matplotlib style for every figure in the report."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.figsize": (8, 4), "figure.dpi": 110,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 12,
        "text.color": TEXT, "axes.labelcolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "axes.edgecolor": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
    })


def bar_chart(labels, values, title, xlabel, ylabel, colors=None, reference=None,
              reference_label=None, label_first=0, percent=False, horizontal=False):
    """Draws a single-series bar chart.

    Args:
        labels(list of str): The category of each bar
        values(list of float): The height (or length) of each bar
        title(str): Chart title; xlabel(str), ylabel(str): axis titles
        colors(list of str or None): One color per bar (None: all blue)
        reference(float or None): Draws a dashed reference line at this value
        reference_label(str or None): Text label for the reference line
        label_first(int): Direct-label the values of the first this-many bars
        percent(bool): Format values as percentages
        horizontal(bool): Draw horizontal bars (first label at the top)
    """
    fig, ax = plt.subplots(figsize=(8, 4) if not horizontal else (8, 0.28 * len(labels) + 1.2))
    colors = colors or [SERIES[0]] * len(values)
    positions = list(range(len(values)))
    fmt = (lambda v: f"{v:.0%}") if percent else (lambda v: f"{v:.3f}")
    if horizontal:
        ax.barh(positions, values, height=0.7, color=colors)
        ax.invert_yaxis()
        ax.set_yticks(positions, labels)
        ax.grid(axis="y", visible=False)
        for i in range(min(label_first, len(values))):
            ax.text(values[i], i, " " + fmt(values[i]), va="center", fontsize=9, color=TEXT_SECONDARY)
        if reference is not None:
            ax.axvline(reference, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    else:
        ax.bar(positions, values, width=0.7, color=colors)
        ax.set_xticks(positions, labels)
        ax.grid(axis="x", visible=False)
        for i in range(min(label_first, len(values))):
            ax.text(i, values[i], fmt(values[i]), ha="center", va="bottom", fontsize=9,
                    color=TEXT_SECONDARY)
        if reference is not None:
            ax.axhline(reference, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
            if reference_label:
                ax.text(len(values) - 0.5, reference, reference_label, ha="right", va="bottom",
                        fontsize=9, color=TEXT_SECONDARY)
    if percent:
        axis = ax.xaxis if horizontal else ax.yaxis
        axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    plt.show()


def grouped_bar_chart(categories, series, title, ylabel, ylim=None):
    """Draws a grouped bar chart: one group per category, one bar per series.

    Args:
        categories(list of str): The group labels (x axis)
        series(dict): {series name: list of values (parallel to categories)}, at most 4 series
        title(str): Chart title; ylabel(str): y axis title
        ylim(tuple or None): y axis limits
    """
    fig, ax = plt.subplots(figsize=(9, 4.2))
    n_series = len(series)
    width = 0.8 / n_series
    for s, (name, values) in enumerate(series.items()):
        offsets = [i - 0.4 + width * (s + 0.5) for i in range(len(categories))]
        # a thin surface-colored edge keeps a gap between adjacent bars
        ax.bar(offsets, values, width=width, color=SERIES[s], edgecolor=SURFACE, linewidth=1.5,
               label=name)
    ax.set_xticks(range(len(categories)), categories)
    ax.grid(axis="x", visible=False)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(ncol=n_series, loc="upper left", bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    plt.show()


def line_chart(x_labels, series, title, xlabel, ylabel):
    """Draws a line chart with markers, one line per series (at most 4), labeled at the line ends.

    Args:
        x_labels(list of str): The x positions (evenly spaced categories)
        series(dict): {series name: list of y values (parallel to x_labels)}
        title(str): Chart title; xlabel(str), ylabel(str): axis titles
    """
    fig, ax = plt.subplots(figsize=(8, 4.4))
    positions = list(range(len(x_labels)))
    for s, (name, values) in enumerate(series.items()):
        ax.plot(positions, values, color=SERIES[s], marker="o", label=name)
    # end-of-line labels, spread apart vertically so close lines do not overlap
    all_values = [v for values in series.values() for v in values]
    min_gap = 0.06 * (max(all_values) - min(all_values))
    ends = sorted((values[-1], name) for name, values in series.items())
    label_y = []
    for value, _ in ends:
        label_y.append(max(value, label_y[-1] + min_gap) if label_y else value)
    for (_, name), y in zip(ends, label_y):
        ax.text(positions[-1] + 0.15, y, name, va="center", fontsize=9, color=TEXT_SECONDARY)
    ax.set_xticks(positions, x_labels)
    ax.set_xlim(-0.3, len(x_labels) - 0.2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=len(series))
    fig.tight_layout()
    plt.show()


def distribution_chart(series, bins, title, xlabel, ylabel):
    """Draws the distribution of each series as a percentage histogram outline (step line).

    Args:
        series(dict): {series name: list of numeric values}, at most 4 series
        bins(list of float): The histogram bin edges
        title(str): Chart title; xlabel(str), ylabel(str): axis titles
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    for s, (name, values) in enumerate(series.items()):
        weights = [1 / len(values)] * len(values)
        ax.hist(values, bins=bins, weights=weights, histtype="step", linewidth=2,
                color=SERIES[s], label=name)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper right")
    fig.tight_layout()
    plt.show()


def print_table(header, rows, float_digits=3):
    """Prints rows as an aligned text table (floats rounded to float_digits).

    Args:
        header(list of str): The column names
        rows(list of list of obj): The table rows
        float_digits(int): Number of decimals for float values
    """
    text_rows = [[f"{v:.{float_digits}f}" if isinstance(v, float) else str(v) for v in row]
                 for row in rows]
    widths = [max(len(str(h)), *(len(r[i]) for r in text_rows)) for i, h in enumerate(header)]
    print("  ".join(str(h).ljust(w) for h, w in zip(header, widths)))
    print("  ".join("-" * w for w in widths))
    for row in text_rows:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))
