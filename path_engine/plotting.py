from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.widgets import CheckButtons


@dataclass
class ChartLayers:
    simulated_paths: list[Line2D] = field(default_factory=list)
    median: Line2D | None = None
    band: PolyCollection | None = None
    actual: Line2D | None = None


def plot_simulated_paths(
    ax: plt.Axes,
    future_times: pd.DatetimeIndex | np.ndarray,
    price_paths: np.ndarray,
) -> list[Line2D]:
    path_lines = []
    for path in price_paths:
        line, = ax.plot(future_times, path, color="steelblue", alpha=0.08, linewidth=1)
        path_lines.append(line)
    return path_lines


def plot_summary_layers(
    ax: plt.Axes,
    future_times: pd.DatetimeIndex | np.ndarray,
    price_paths: np.ndarray,
    *,
    median_label: str = "Median path",
    band_label: str = "10–90% band",
) -> tuple[Line2D, PolyCollection]:
    median_path = np.median(price_paths, axis=0)
    lower_band = np.percentile(price_paths, 10, axis=0)
    upper_band = np.percentile(price_paths, 90, axis=0)

    median_line, = ax.plot(future_times, median_path, color="darkorange", linewidth=2, label=median_label)
    band = ax.fill_between(
        future_times,
        lower_band,
        upper_band,
        color="darkorange",
        alpha=0.15,
        label=band_label,
    )
    return median_line, band


def add_layer_toggles(fig: Figure, layers: ChartLayers, *, include_actual: bool = False) -> None:
    labels = ["Simulated paths", "Median", "90% band"]
    visibility = [True, True, True]
    if include_actual:
        labels.append("Actual")
        visibility.append(True)

    toggle_axis = fig.add_axes([0.012, 0.32, 0.13, 0.04 + 0.045 * len(labels)])
    toggle_axis.set_facecolor("#f5f5f5")
    checkbox = CheckButtons(toggle_axis, labels, visibility)

    def on_toggle(_label: str) -> None:
        status = checkbox.get_status()
        for line in layers.simulated_paths:
            line.set_visible(status[0])
        if layers.median is not None:
            layers.median.set_visible(status[1])
        if layers.band is not None:
            layers.band.set_visible(status[2])
        if include_actual and layers.actual is not None:
            layers.actual.set_visible(status[3])
        fig.canvas.draw_idle()

    checkbox.on_clicked(on_toggle)


def finalize_chart(fig: Figure, ax: plt.Axes, title: str, *, interactive: bool) -> None:
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Price")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    if interactive:
        fig.subplots_adjust(left=0.16)
    else:
        fig.tight_layout()


def show_chart(fig: Figure, *, show: bool, output_path: str | None, saved_message: str) -> None:
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(saved_message.format(output_path))
        plt.close(fig)
    elif show:
        plt.show()
    else:
        plt.close(fig)
