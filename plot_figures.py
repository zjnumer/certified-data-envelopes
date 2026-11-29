from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter
import matplotlib.tri as mtri
import numpy as np


POINTS_PER_MM = 72 / 25.4


TEX_FONT_SCALE = 72.27 / 72


FIGURE_ONE_WIDTH_MM = 57.6


FIGURE_TWO_WIDTH_MM = 74.16


FIGURE_ONE_HEIGHT_PT = 121


FIGURE_ONE_RECT = (33.2, 22, 128, 96)


FIGURE_TWO_HEIGHT_PT = 154.25


FIGURE_TWO_RECT = (42, 32.25, 166, 119)


def column(rows: list[dict[str, str]], key: str) -> list[float]:
    return [float(row[key]) for row in rows]


def create_panel(
    width_mm: float, height: float, rect: tuple[float, float, float, float]
) -> tuple[plt.Figure, plt.Axes]:
    width = width_mm * POINTS_PER_MM
    left, bottom, plot_width, plot_height = rect
    figure = plt.figure(figsize=(width / 72, height / 72))
    axes = figure.add_axes(
        (left / width, bottom / height, plot_width / width, plot_height / height)
    )
    return figure, axes


def create_figure_one_panel() -> tuple[plt.Figure, plt.Axes]:
    figure, axes = create_panel(
        FIGURE_ONE_WIDTH_MM, FIGURE_ONE_HEIGHT_PT, FIGURE_ONE_RECT
    )
    axes.tick_params(axis="both", labelsize=6.5 * TEX_FONT_SCALE, pad=2)
    for axis in (axes.xaxis, axes.yaxis):
        axis.label.set_size(7 * TEX_FONT_SCALE)
        axis.labelpad = 2
    return figure, axes


def add_panel_label(figure: plt.Figure, axes: plt.Axes, label: str) -> None:
    rect = axes.get_position()
    height = 72 * figure.get_figheight()
    figure.text(
        rect.x0 + rect.width / 2,
        4 / height,
        label,
        ha="center",
        va="baseline",
        fontsize=8 * TEX_FONT_SCALE,
    )


def configure_log_ticks(axis) -> None:
    axis.set_major_locator(LogLocator(base=10))
    axis.set_major_formatter(LogFormatterMathtext(base=10))
    axis.set_minor_formatter(NullFormatter())


def save_panel(figure: plt.Figure, output: Path) -> None:
    figure.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def plot_line_figures(reported, adaptive, output_dir):
    if len(reported) != 9 or len(adaptive) != 20:
        raise ValueError(
            "The archived mesh counts do not match the manuscript figures."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    style = {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "font.size": 8 * TEX_FONT_SCALE,
        "axes.labelsize": 8 * TEX_FONT_SCALE,
        "axes.labelpad": 3,
        "xtick.labelsize": 8 * TEX_FONT_SCALE,
        "ytick.labelsize": 8 * TEX_FONT_SCALE,
        "xtick.major.pad": 3,
        "ytick.major.pad": 3,
        "lines.linewidth": 0.8,
        "lines.markersize": 3,
        "lines.markeredgewidth": 0.6,
        "lines.markerfacecolor": "white",
        "axes.linewidth": 0.55,
        "axes.grid": False,
        "savefig.bbox": "standard",
        "savefig.transparent": False,
    }
    with mpl.rc_context(style):
        figure, axes = create_figure_one_panel()
        axes.set_xscale("log")
        axes.set_yscale("log")
        mesh_diameter = column(reported, "h_max")
        axes.plot(
            mesh_diameter,
            column(reported, "midpoint_max_violation"),
            "o-",
            color="#0072B2",
            label=r"$\max_T\underline{\omega}_T^{\mathrm{mid}}$",
        )
        axes.plot(
            mesh_diameter,
            column(reported, "max_hat_envelope_width"),
            "s--",
            color="#D55E00",
            label=r"$2\max_T\widehat{\delta}_T$",
        )
        axes.set_xlim(3.2e-2, 3.1e-1)
        axes.set_xticks(
            [4.0e-2, 1.0e-1, 2.0e-1],
            [r"$4\times10^{-2}$", r"$10^{-1}$", r"$2\times10^{-1}$"],
        )
        axes.xaxis.set_minor_formatter(NullFormatter())
        configure_log_ticks(axes.yaxis)
        axes.set_xlabel(r"$h_{\max}$")
        axes.set_ylabel("Defect and error bounds", y=0.475)
        legend = axes.legend(
            loc="upper left",
            fontsize=6.5 * TEX_FONT_SCALE,
            handlelength=1.5,
            handletextpad=0.55,
            labelspacing=0.32,
            borderpad=0.30,
            borderaxespad=0.45,
            framealpha=0.8,
            facecolor="white",
            edgecolor="0.4",
        )
        legend.get_frame().set_linewidth(0.42)
        save_panel(figure, output_dir / "fig1a.pdf")

        figure, axes = create_figure_one_panel()
        axes.set_xscale("log")
        axes.set_yscale("linear")
        axes.plot(
            column(reported, "cells"),
            column(reported, "midpoint_violating_fraction"),
            "d-",
            color="black",
        )
        axes.set_xlim(100, 15000)
        axes.set_ylim(0, 1.07)
        configure_log_ticks(axes.xaxis)
        axes.set_xlabel(r"$|\mathcal{T}_h|$")
        axes.set_ylabel(r"$r_{\mathrm{wit},h}$")
        save_panel(figure, output_dir / "fig1b.pdf")

        figure, axes = create_panel(
            FIGURE_TWO_WIDTH_MM, FIGURE_TWO_HEIGHT_PT, FIGURE_TWO_RECT
        )
        axes.set_xscale("log")
        axes.set_yscale("log")
        axes.plot(
            column(adaptive, "cells"),
            column(adaptive, "eta_data_hat2_probe"),
            "s-",
            color="black",
        )
        axes.set_xlim(35, 16000)
        configure_log_ticks(axes.xaxis)
        configure_log_ticks(axes.yaxis)
        axes.set_xlabel(r"$|\mathcal{T}_\ell|$")
        axes.set_ylabel(r"$\widehat{\eta}_{\mathrm{dat},\ell}^2$ for $v_0$")
        for spine in axes.spines.values():
            spine.set_linewidth(0.60)
        save_panel(figure, output_dir / "fig2.pdf")


def save_field_panels(panels, output_dir: Path) -> None:
    panel_size, plot_bottom = 109, 40
    plot_left_a = 30
    plot_left_b = 18.7
    height = plot_bottom + panel_size + 6.5
    style = {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "axes.labelsize": 8 * TEX_FONT_SCALE,
        "axes.labelpad": 3,
        "axes.linewidth": 0.60,
        "axes.grid": False,
        "savefig.bbox": "standard",
    }
    palette = mpl.colors.LinearSegmentedColormap.from_list(
        "muted_blue_brown", ["#4D7187", "#F1EFEB", "#B7876B"], N=256
    )
    with mpl.rc_context(style):
        spatial_ticks = np.linspace(0, 1, 6)
        for j, ((n, ns, projected), left) in enumerate(
            zip(panels, (plot_left_a, plot_left_b), strict=True)
        ):
            points = np.array(
                [vertex for triangle in projected for vertex in triangle], dtype=float
            )
            triangles = np.arange(len(points)).reshape(-1, 3)
            triangulation = mtri.Triangulation(points[:, 0], points[:, 1], triangles)
            fig, ax = create_panel(
                FIGURE_ONE_WIDTH_MM, height, (left, plot_bottom, panel_size, panel_size)
            )
            image = ax.tripcolor(
                triangulation,
                points[:, 2],
                shading="gouraud",
                cmap=palette,
                vmin=-0.7,
                vmax=0.7,
            )
            ax.set(
                aspect="equal",
                xlabel="$x$",
                xlim=(0, 1),
                ylim=(0, 1),
                xticks=spatial_ticks,
                yticks=spatial_ticks,
            )
            ax.tick_params(labelsize=8 * TEX_FONT_SCALE, width=0.60, length=2, pad=1.2)
            ax.tick_params(axis="x", length=3.5, pad=3)
            if j == 0:
                ax.set_ylabel("$y$", labelpad=1)
            else:
                width = FIGURE_ONE_WIDTH_MM * POINTS_PER_MM
                color_left = left + panel_size + 3.7
                color_ax = fig.add_axes(
                    (
                        color_left / width,
                        plot_bottom / height,
                        3.5 / width,
                        panel_size / height,
                    )
                )
                colorbar = fig.colorbar(
                    image, cax=color_ax, ticks=np.linspace(-0.6, 0.6, 7)
                )
                colorbar.set_label("$u_t(x,y)$", labelpad=-2.35)
                colorbar.ax.tick_params(
                    labelsize=8 * TEX_FONT_SCALE, width=0.60, length=1.3, pad=0.85
                )
                colorbar.outline.set_linewidth(0.60)
                colorbar.solids.set_rasterized(False)
                colorbar.solids.set_edgecolor("face")
                colorbar.solids.set_linewidth(0.15)
            add_panel_label(fig, ax, rf"({'ab'[j]}) $n={n},\ N_s={ns}$")
            save_panel(fig, output_dir / f"fig3{'ab'[j]}.pdf")
