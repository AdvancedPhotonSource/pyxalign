from __future__ import annotations

from typing import Optional, List

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QDoubleSpinBox,
    QPushButton,
)

import pyxalign.data_structures.projections as p
from pyxalign.api.enums import MaskSource
from pyxalign.interactions.utils.loading_display_tools import loading_bar_wrapper
from pyxalign.interactions.utils.misc import switch_to_matplotlib_qt_backend, center_window_on_screen
from pyxalign.mask import get_simulated_probe_for_masks, place_patches_fourier_batch
from pyxalign.interactions.viewers.base import IndexSelectorWidget
from pyxalign.mask import clip_masks

"""
Interactive mask threshold selector based on pyqtgraph and the shared
IndexSelectorWidget used elsewhere in pyxalign.

This file replaces the previous Matplotlib-based implementation with a fast
Qt/pyqtgraph GUI and removes the bespoke slider / play logic in favour of the
centralised IndexSelectorWidget (see plotting/interactive/base.py).
"""


# ------------------------------------------------------------------------------
# Pyqtgraph canvas helper
# ------------------------------------------------------------------------------


class PGCanvas(QWidget):
    """
    Lightweight container holding three pyqtgraph ImageItems for:

      1. The binary mask
      2. mask * projection
      3. (1 - mask) * projection

    update_mask_plot(...) populates the images.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent=parent)

        self.graphics_layout = pg.GraphicsLayoutWidget()
        # 3 columns in a single row
        self.plot_mask = self.graphics_layout.addPlot(0, 0)
        self.plot_masked = self.graphics_layout.addPlot(0, 1)
        self.plot_inv = self.graphics_layout.addPlot(0, 2)

        for p in (self.plot_mask, self.plot_masked, self.plot_inv):
            p.setAspectLocked(True)

        self.img_mask = pg.ImageItem()
        self.img_masked = pg.ImageItem()
        self.img_inv = pg.ImageItem()

        self.plot_mask.addItem(self.img_mask)
        self.plot_masked.addItem(self.img_masked)
        self.plot_inv.addItem(self.img_inv)

        # Layout wrapper
        layout = QVBoxLayout()
        layout.addWidget(self.graphics_layout)
        self.setLayout(layout)

    # --------------------------------------------------------------------- #
    # Public API called from ThresholdSelector
    # --------------------------------------------------------------------- #

    def update_mask_plot(
        self,
        masks: np.ndarray,
        projections: np.ndarray,
        idx: int,
        threshold: float,
        binarize: bool = True,
    ) -> None:
        """Update displayed images for frame *idx* and *threshold*.

        The logic matches the former Matplotlib implementation. When
        *binarize* is `False` the masks are displayed as they are,
        without applying *threshold*.
        """
        clipped_masks = (masks[idx] * 1).copy()
        if binarize:
            clip_idx = clipped_masks > threshold
            clipped_masks[:] = 0
            clipped_masks[clip_idx] = 1

        # projection processing: amplitude or angle
        if np.isrealobj(projections[0, 0, 0]):

            def process_func(x):
                return x
        else:
            process_func = np.angle

        img_mask = clipped_masks
        img_masked = clipped_masks * process_func(projections[idx])
        img_inv = (1 - clipped_masks) * process_func(projections[idx])

        # pyqtgraph wants shape (rows, cols) – our arrays already comply
        self.img_mask.setImage(img_mask.T, autoLevels=True)
        self.img_masked.setImage(img_masked.T, autoLevels=True)
        self.img_inv.setImage(img_inv.T, autoLevels=True)

        # Titles
        self.plot_mask.setTitle("Mask")
        self.plot_masked.setTitle("Mask × Projection")
        self.plot_inv.setTitle("(1 - Mask) × Projection")


# ------------------------------------------------------------------------------
# Main interactive widget
# ------------------------------------------------------------------------------


class ThresholdSelector(QWidget):
    """Interactive tool to choose a binary-threshold for automatically
    generated “probe-patch” masks.

    Signals
    -------
    masks_created : np.ndarray
        Emitted once the user presses *Select and Finish*, containing the
        clipped/binary masks.
    """

    masks_created = pyqtSignal(np.ndarray)

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        projections: "p.Projections",
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent=parent)

        self.projections = projections
        self.options = self.projections.options.mask_from_positions

        if self.options.use_simulated_probe:
            probe = get_simulated_probe_for_masks(self.projections.probe, self.options.probe)
        else:
            probe = self.projections.probe
        # Precompute masks (floating-point values)
        load_bar_func_wrapper = loading_bar_wrapper(
            "Initializing masks...", block_all_windows=True
        )(place_patches_fourier_batch)
        masks = load_bar_func_wrapper(
            self.projections.data.shape,
            probe,
            self.projections.probe_positions.data,
        )

        # Basic state
        self.masks = masks
        self.num_frames = len(masks)
        self.threshold = self.options.threshold
        self._playing = False

        # -------------------------------------------------------------- #
        # Visual components
        # -------------------------------------------------------------- #

        # Pyqtgraph canvas
        self.pg_canvas = PGCanvas(self)

        # Index selector (slider + spinbox + optional play)
        self.index_selector = IndexSelectorWidget(self.num_frames, 0, parent=self)
        self.slider = self.index_selector.slider
        self.spinbox = self.index_selector.spinbox
        self.play_button = self.index_selector.play_button
        self.timer = self.index_selector.play_timer  # QTimer from widget

        # Threshold spinbox
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1e9)
        self.threshold_spin.setDecimals(3)
        self.threshold_spin.setValue(self.threshold)
        self.threshold_spin.valueChanged.connect(self._on_threshold_changed)

        # Finish / accept button
        self.finish_button = QPushButton("Select and Finish")
        self.finish_button.setStyleSheet("background-color: blue; color: white;")
        self.finish_button.clicked.connect(self._finish)

        # -------------------------------------------------------------- #
        # Layout
        # -------------------------------------------------------------- #

        main_layout = QVBoxLayout(self)
        main_layout.addWidget(self.pg_canvas)

        # threshold controls layout
        thresh_layout = QHBoxLayout()
        thresh_layout.addWidget(QLabel("Threshold"))
        thresh_layout.addWidget(self.threshold_spin)
        thresh_layout.addStretch()
        thresh_layout.addWidget(self.finish_button)
        main_layout.addLayout(thresh_layout)

        main_layout.addWidget(self.index_selector)

        # -------------------------------------------------------------- #
        # Signal wiring
        # -------------------------------------------------------------- #

        self.slider.valueChanged.connect(self._update_plot)
        self.spinbox.valueChanged.connect(self._update_plot)
        self.play_button.clicked.connect(self._toggle_play)
        self.timer.timeout.connect(self._next_frame)

        # Initial draw
        self._update_plot(initial=True)

        # Window properties
        self.setWindowTitle("Threshold Selector")
        self.resize(1000, 650)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _on_threshold_changed(self) -> None:
        self.threshold = self.threshold_spin.value()
        self._update_plot()

    def _update_plot(self, value: int | None = None, *, initial: bool = False) -> None:
        """Refresh pyqtgraph images.

        Called when slider/spinbox changes or threshold changes.
        """
        if value is None:  # called from threshold change
            value = self.slider.value()
        self.pg_canvas.update_mask_plot(
            self.masks,
            self.projections.data,
            idx=value,
            threshold=self.threshold,
        )
        # Force initial autoscale to avoid first-frame low contrast
        if initial:
            for img in (self.pg_canvas.img_mask, self.pg_canvas.img_masked, self.pg_canvas.img_inv):
                img.setImage(img.image, autoLevels=True)

    # ------------------------------------------------------------------ #
    # Playback helpers
    # ------------------------------------------------------------------ #

    def _toggle_play(self) -> None:
        if self._playing:
            self.timer.stop()
            self.play_button.setText("Play")
        else:
            self.timer.start()
            self.play_button.setText("Pause")
        self._playing = not self._playing

    def _next_frame(self) -> None:
        current = self.slider.value()
        next_idx = (current + 1) % self.num_frames
        self.slider.setValue(next_idx)

    # ------------------------------------------------------------------ #
    # Finish & emit
    # ------------------------------------------------------------------ #

    def _finish(self) -> None:
        """Disable UI, clip masks, emit signal, close window."""
        # Stop any playback
        self.timer.stop()

        # Convert masks to binary using final threshold (in-place; no thread needed).
        clipped = clip_masks(self.masks, self.threshold)

        # Replace projections.masks (always assign, never copy in-place; the in-place
        # path kept self.masks and projections.masks as separate allocations, preventing
        # the large float array from being freed when the widget closes).
        self.projections.masks = clipped
        # update threshold in projection options and record mask source
        self.projections.options.mask_from_positions.threshold = self.threshold
        self.projections.mask_source = MaskSource.PROBE_POSITIONS
        print(f"Selected threshold value: {self.threshold}")

        # Release the large masks array from ThresholdSelector; projections.masks now
        # holds the only reference, so it will be freed when the caller reassigns it.
        self.masks = None

        # Emit and close
        self.masks_created.emit(self.projections.masks)
        self.close()


@switch_to_matplotlib_qt_backend
def launch_mask_builder(
    projections: "p.Projections",
    wait_until_closed: bool = False,
):
    """Launch the GUI for interactively building masks from the probe
    positions. This GUI first by places a probe at each probe position using
    FFT-based convolution and then the user interactively sets the threshold
    above which the mask is equal to 1.

    Args:
        projections (Projections): projections object to create masks
            for. The projections object must have probe positions in
            order to run this function.
        wait_until_closed (bool): if `True`, the application starts a
            blocking call until the GUI window is closed.

    Example:
        Launch the mask creation
        GUI::
            gui = pyxalign.gui.launch_mask_builder(task.complex_projections)
    """
    app = QApplication.instance() or QApplication([])
    gui = ThresholdSelector(projections)
    center_window_on_screen(gui, width_fraction=0.75, height_fraction=0.75)
    gui.show()
    gui.setAttribute(Qt.WA_DeleteOnClose)
    if wait_until_closed:
        app.exec_()
    return gui
