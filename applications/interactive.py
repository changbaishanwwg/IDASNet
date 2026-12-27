"""Interactive berry-level TSS prediction with SAM 2.1 Large and IDASNet (Fig. 9)."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from matplotlib import font_manager, patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button
from scipy.stats import gaussian_kde

from data.build import PROCESSING_METHODS, WAVELENGTHS
from data.segmentation import load_sam, mean_spectrum, point_mask, roi_indices
from idasnet.inference import load_checkpoint, predict_spectra


TSS_COLOURS = LinearSegmentedColormap.from_list("TSS", [
    (0.00, (1.00, 0.98, 0.75)),
    (0.35, (1.00, 0.78, 0.35)),
    (0.68, (1.00, 0.45, 0.12)),
    (1.00, (0.82, 0.00, 0.00)),
])
PLOT_FONT = "Times New Roman" if "Times New Roman" in font_manager.get_font_names() else "DejaVu Serif"


def pseudo_rgb(cube, wavelengths):
    indices = [list(wavelengths).index(nm) for nm in (770, 745, 730)]
    image = np.asarray(cube[:, :, indices], dtype=float)
    lo, hi = np.nanpercentile(image, [1, 99], axis=(0, 1))
    return (np.clip((image - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)


class BerryViewer:
    def __init__(self, figure, cube, predictor, models, device, output):
        self.figure = figure
        self.cube = cube
        self.predictor = predictor
        self.models = models
        self.device = device
        self.output = output
        self.pending = None
        self.records = []
        self.masks = []

        rgb = pseudo_rgb(cube, WAVELENGTHS)
        predictor.set_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.image, self.density = figure.subplots(1, 2, width_ratios=[1.35, 1])
        figure.subplots_adjust(left=0.035, right=0.945, bottom=0.205, top=0.90, wspace=0.22)
        self.image.imshow(rgb)
        self.image.set_axis_off()
        self.image.set_title("Berry TSS (°Brix)", loc="left", fontweight="bold")
        self.ramp = ScalarMappable(norm=Normalize(12, 19), cmap=TSS_COLOURS)
        self.bar = figure.colorbar(self.ramp, ax=self.density, fraction=0.055, pad=0.045, aspect=23)
        self.bar.set_label("Predicted TSS (°Brix)", fontfamily=PLOT_FONT, fontsize=13)
        self.overlay = np.zeros((*rgb.shape[:2], 4), dtype=np.float32)
        self.layer = self.image.imshow(self.overlay)
        self.preview = self.image.imshow(np.zeros_like(self.overlay), visible=False)
        self.update_distribution()

        self.status = figure.text(0.04, 0.073, "Click inside a berry to preview its mask.", fontsize=11)
        self.confirm_button = Button(figure.add_axes([0.64, 0.04, 0.16, 0.085]), "Confirm (Enter)",
                                     color="#ffe4a3", hovercolor="#ffc759")
        self.cancel_button = Button(figure.add_axes([0.815, 0.04, 0.155, 0.085]), "Cancel (Esc)",
                                    color="#edf0f3", hovercolor="#d6dee6")
        self.confirm_button.on_clicked(self.confirm)
        self.cancel_button.on_clicked(self.cancel)
        figure.canvas.mpl_connect("button_press_event", self.on_click)
        figure.canvas.mpl_connect("key_press_event", self.on_key)

    def message(self, text):
        self.status.set_text(text)
        self.figure.canvas.draw_idle()

    def clear_preview(self):
        self.pending = None
        self.preview.set_visible(False)

    def on_key(self, event):
        if event.key == "enter":
            self.confirm()
        elif event.key == "escape":
            self.cancel()

    def on_click(self, event):
        if event.inaxes is not self.image or event.button != 1 or self.image.get_navigate_mode():
            return
        if event.xdata is None or event.ydata is None:
            return
        x, y = int(round(event.xdata)), int(round(event.ydata))
        if not (0 <= y < self.cube.shape[0] and 0 <= x < self.cube.shape[1]):
            return
        self.clear_preview()
        if any(mask[y, x] for mask in self.masks):
            self.message("This berry has already been measured.")
            return
        try:
            mask = point_mask(self.predictor, [x, y], self.cube.shape[:2])
        except (ValueError, RuntimeError) as exc:
            self.message(str(exc))
            return
        if not mask[y, x]:
            self.message("The mask missed the selected point. Click again inside the berry.")
            return
        self.pending = (x, y, mask)
        tint = np.zeros_like(self.overlay)
        tint[mask] = (0.05, 0.85, 0.85, 0.5)
        self.preview.set_data(tint)
        self.preview.set_visible(True)
        self.message("Check the highlighted berry. Confirm, cancel or click another point.")

    def cancel(self, event=None):
        if self.pending is not None:
            self.clear_preview()
            self.message("Selection cancelled. Click inside another berry.")

    def confirm(self, event=None):
        if self.pending is None:
            return
        x, y, mask = self.pending
        try:
            pixels = self.cube[roi_indices(mask)].astype(np.float32, copy=False)
            spectrum = mean_spectrum(pixels)
            value = float(predict_spectra(self.models, spectrum[None], self.device)[0])
        except (ValueError, RuntimeError) as exc:
            self.message(str(exc))
            return
        self.clear_preview()
        self.masks.append(mask)
        self.records.append({
            "berry_id": len(self.masks), "point_x": x, "point_y": y,
            "mask_pixels": int(mask.sum()), "predicted_TSS": value,
        })
        # Keep the Fig. 9 scale unless a prediction falls outside its range.
        low, high = self.ramp.get_clim()
        if value < low or value > high:
            self.ramp.set_clim(min(low, np.floor(value - 0.5)), max(high, np.ceil(value + 0.5)))
            for region, row in zip(self.masks, self.records):
                self.colour_berry(region, row["predicted_TSS"])
        else:
            self.colour_berry(mask, value)
        self.layer.set_data(self.overlay)
        cy, cx = np.argwhere(mask).mean(axis=0)
        if not mask[int(cy), int(cx)]:
            cx, cy = x, y
        self.image.text(cx, cy, f"{value:.2f}", ha="center", va="center", fontsize=9,
                        color="white", fontfamily=PLOT_FONT, fontweight="bold",
                        path_effects=[patheffects.withStroke(linewidth=1.4, foreground="#202020")])
        self.update_distribution()
        self.save()
        self.message(f"Saved {value:.2f} °Brix. Click inside another berry or close the window.")

    def colour_berry(self, mask, value):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(self.overlay, contours, -1, (0.12, 0.12, 0.12, 1), 4)
        self.overlay[mask] = self.ramp.to_rgba(value)
        cv2.drawContours(self.overlay, contours, -1, (1, 1, 1, 1), 2)

    def update_distribution(self):
        ax = self.density
        ax.clear()
        ax.set_title("Within-cluster distribution", loc="left", fontweight="bold")
        ax.set_xlabel("Predicted TSS (°Brix)", fontfamily=PLOT_FONT, fontsize=13)
        ax.set_ylabel("Density", fontfamily=PLOT_FONT, fontsize=13)
        low, high = self.ramp.get_clim()
        ax.set_xlim(low, high)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.tick_params(direction="in", labelsize=11)
        self.bar.set_ticks([x for x in ax.get_xticks() if low <= x <= high])
        for tick in ax.get_xticklabels() + self.bar.ax.get_yticklabels():
            tick.set_fontfamily(PLOT_FONT)
        values = np.array([row["predicted_TSS"] for row in self.records])
        if not len(values):
            ax.set_yticks([])
            ax.text(0.5, 0.5, "Confirm a berry to see its TSS.", transform=ax.transAxes,
                    ha="center", va="center", color="#55626b")
            return

        mean = values.mean()
        summary = f"n = {len(values)}\nMean = {mean:.2f} °Brix"
        if len(values) > 1:
            summary += f"\nSD = {values.std(ddof=1):.2f} °Brix"
        ax.text(0.96, 0.96, summary, transform=ax.transAxes, ha="right", va="top",
                fontfamily=PLOT_FONT, fontsize=12, multialignment="left",
                bbox={"facecolor": "white", "edgecolor": "#202020", "linewidth": 0.8})
        if len(values) >= 2 and values.std() > 1e-8:
            kde = gaussian_kde(values)
            margin = 4 * np.sqrt(kde.covariance[0, 0])
            grid = np.linspace(max(low, values.min() - margin), min(high, values.max() + margin), 500)
            density = kde(grid)
            top = density.max() * 1.35
            fill = ax.fill_between(grid, density, color="none")
            gradient = ax.imshow(np.linspace(low, high, 256)[None, :], extent=(low, high, 0, top),
                                 cmap=self.ramp.cmap, norm=self.ramp.norm, aspect="auto")
            gradient.set_clip_path(fill.get_paths()[0], ax.transData)
            ax.plot(grid, density, color="#202020", linewidth=1.4)
            ax.axvline(mean, color="#202020", linestyle="--", linewidth=1)
            ax.set_ylim(0, top)
            pd.DataFrame({"predicted_TSS": grid, "density": density}).to_csv(
                self.output / "KDE.csv", index=False
            )
        else:
            ax.axvline(mean, color=self.ramp.to_rgba(mean), linewidth=3)
            ax.set_yticks([])
        for tick in ax.get_yticklabels():
            tick.set_fontfamily(PLOT_FONT)

    def save(self):
        pd.DataFrame(self.records).to_csv(self.output / "berry_predictions.csv", index=False)
        np.savez_compressed(self.output / "berry_masks.npz", masks=np.stack(self.masks))
        controls = (self.status, self.confirm_button.ax, self.cancel_button.ax)
        for item in controls:
            item.set_visible(False)
        try:
            self.figure.savefig(self.output / "Figure9.png", dpi=300, bbox_inches="tight")
        finally:
            for item in controls:
                item.set_visible(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cube", type=Path, required=True, help="Calibrated reflectance .npy (H, W, 151)")
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--sam-weights", type=Path, required=True, help="Path to sam2.1_l.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory.")
    cube = np.load(args.cube, mmap_mode="r", allow_pickle=False)
    if cube.ndim != 3 or cube.shape[-1] != len(WAVELENGTHS):
        parser.error("Expected calibrated reflectance with 151 bands from 350 to 1100 nm.")
    models = []
    for path in args.checkpoints:
        model, saved = load_checkpoint(path, args.device)
        info = saved["input_metadata"]
        if info["processing_methods"] != PROCESSING_METHODS or info["wavelengths"] != WAVELENGTHS:
            parser.error("Checkpoint channel order or wavelengths differ from the image pipeline.")
        models.append(model)
    predictor = load_sam(args.sam_weights, args.device)
    args.output.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(13, 7))
    figure.canvas.manager.set_window_title("IDASNet | Berry TSS")
    viewer = BerryViewer(figure, cube, predictor, models, args.device, args.output)
    viewer.figure.canvas.draw_idle()
    plt.show()


if __name__ == "__main__":
    main()

