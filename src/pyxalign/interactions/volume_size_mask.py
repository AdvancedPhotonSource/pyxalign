"""
Interactive builder for projection masks derived from the reconstructed
volume size.

The masked region of each projection corresponds to the rays that pass
entirely through the reconstructed volume. The regions that are left out
are the fading edges of the projection, where the rays only clip part of
the volume, and the empty region outside of the volume window.
"""

from typing import Optional

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import pyxalign.data_structures.projections as p
from pyxalign.api.enums import MaskSource, VolumeMaskShape
from pyxalign.interactions.custom import (
    NoScrollDoubleSpinBox,
    NoScrollSpinBox,
    action_button_style_sheet,
)
from pyxalign.interactions.mask import PGCanvas
from pyxalign.interactions.utils.loading_display_tools import loading_bar_wrapper
from pyxalign.interactions.utils.misc import (
    center_window_on_screen,
    switch_to_matplotlib_qt_backend,
)
from pyxalign.interactions.viewers.base import IndexSelectorWidget
from pyxalign.mask import (
    MAXIMUM_MASK_DOWNSAMPLE,
    clip_masks,
    get_mask_downsample_factor,
)

METERS_PER_MICRON = 1e-6

AUTOMATIC_DOWNSAMPLE = 0
"""Downsample spinbox value standing for the automatically chosen factor."""


class NoScrollComboBox(QComboBox):
    """Combo box that ignores the mouse wheel to prevent accidental changes."""

    def wheelEvent(self, event):
        event.ignore()


class VolumeSizeMaskBuilder(QWidget):
    """
    Interactive tool for building projection masks from the size of the
    reconstructed volume.

    The volume width and sample thickness are initialized from the
    projection options. Pressing "Compute Masks" forward projects a
    volume of the selected shape and size, which gives the path length
    of each ray through the volume. The resulting masks are displayed
    and the threshold can be adjusted before the masks are stored in the
    `Projections` object.

    Signals
    -------
    masks_created : np.ndarray
        Emitted once the user presses "Select and Finish", containing
        the binary masks.
    """

    masks_created = pyqtSignal(np.ndarray)

    def __init__(
        self,
        projections: "p.Projections",
        parent: Optional[QWidget] = None,
    ):
        """
        Initialize the volume size mask builder.

        Args:
            projections (Projections): Projections object to create
                masks for.
            parent: Optional parent widget.
        """
        super().__init__(parent=parent)

        self.projections = projections
        self.options = projections.options.masks_from_volume_size

        # Normalized path lengths through the volume, populated by
        # "Compute Masks".
        self.path_lengths: Optional[np.ndarray] = None

        self.setup_parameter_controls()
        self.setup_display_widgets()
        self.setup_layout()
        self._connect_signals()
        self._update_pixel_labels()
        self._set_display_enabled(False)

        self.setWindowTitle("Volume Size Mask Builder")

    # ------------------------------------------------------------------ #
    # UI setup
    # ------------------------------------------------------------------ #

    def setup_parameter_controls(self):
        """Create the controls defining the volume used for the masks."""
        self.shape_combo = NoScrollComboBox()
        for shape in VolumeMaskShape:
            self.shape_combo.addItem(str(shape), shape)
        self.shape_combo.setCurrentIndex(self.shape_combo.findData(self.options.shape))

        self.thickness_spinbox = self._create_length_spinbox(
            self.options.sample_thickness
            if self.options.sample_thickness is not None
            else self.projections.options.experiment.sample_thickness
        )
        self.width_spinbox = self._create_length_spinbox(
            self.options.volume_width
            if self.options.volume_width is not None
            else self.projections.default_volume_width_meters
        )

        self.thickness_pixel_label = QLabel()
        self.width_pixel_label = QLabel()

        self.binarize_checkbox = QCheckBox()
        self.binarize_checkbox.setChecked(self.options.binarize)
        self.binarize_checkbox.setToolTip(
            "Threshold the masks into zeros and ones. Unchecked, the masks are "
            "the path length through the volume normalized by its maximum, "
            "which tapers off over the fading edges of the projection."
        )

        self.threshold_spinbox = NoScrollDoubleSpinBox()
        self.threshold_spinbox.setRange(0.0, 1.0)
        self.threshold_spinbox.setDecimals(3)
        self.threshold_spinbox.setSingleStep(0.01)
        self.threshold_spinbox.setValue(self.options.threshold)
        self.threshold_spinbox.setEnabled(self.options.binarize)

        self.downsample_spinbox = NoScrollSpinBox()
        self.downsample_spinbox.setRange(AUTOMATIC_DOWNSAMPLE, MAXIMUM_MASK_DOWNSAMPLE)
        self.downsample_spinbox.setSpecialValueText("auto")
        self.downsample_spinbox.setValue(
            self.options.downsample
            if self.options.downsample is not None
            else AUTOMATIC_DOWNSAMPLE
        )
        self.downsample_spinbox.setToolTip(
            "Build the masks from a volume shrunk by this factor and interpolate "
            "them back up to the projection size. Larger factors are faster and "
            "place the mask edges less precisely."
        )
        self.downsample_label = QLabel()

        self.compute_button = QPushButton("Compute Masks")
        self.compute_button.setStyleSheet(action_button_style_sheet)

        self.finish_button = QPushButton("Select and Finish")
        self.finish_button.setStyleSheet("background-color: blue; color: white;")
        self.finish_button.setEnabled(False)

    def setup_display_widgets(self):
        """Create the widgets used to display the computed masks."""
        self.pg_canvas = PGCanvas(self)
        self.index_selector = IndexSelectorWidget(
            self.projections.n_projections, 0, parent=self
        )
        self._playing = False

    def setup_layout(self):
        """Setup the widget layout."""
        parameter_group = QGroupBox("Volume Parameters")
        parameter_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        form_layout = QFormLayout()
        form_layout.addRow("Volume shape:", self.shape_combo)
        form_layout.addRow("Sample thickness (um):", self._with_label(
            self.thickness_spinbox, self.thickness_pixel_label
        ))
        form_layout.addRow("Volume width (um):", self._with_label(
            self.width_spinbox, self.width_pixel_label
        ))
        form_layout.addRow("Binarize masks:", self.binarize_checkbox)
        form_layout.addRow("Threshold:", self.threshold_spinbox)
        form_layout.addRow("Downsample:", self._with_label(
            self.downsample_spinbox, self.downsample_label
        ))
        parameter_group.setLayout(form_layout)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.compute_button)
        button_layout.addStretch()
        button_layout.addWidget(self.finish_button)

        main_layout = QVBoxLayout(self)
        main_layout.addWidget(parameter_group)
        main_layout.addLayout(button_layout)
        main_layout.addWidget(self.pg_canvas)
        main_layout.addWidget(self.index_selector)

    def _connect_signals(self):
        """Connect the signals of the parameter controls and display."""
        self.thickness_spinbox.valueChanged.connect(self._on_volume_changed)
        self.width_spinbox.valueChanged.connect(self._on_volume_changed)
        self.shape_combo.currentIndexChanged.connect(self._on_volume_changed)
        self.threshold_spinbox.valueChanged.connect(self._on_threshold_changed)
        self.binarize_checkbox.toggled.connect(self._on_binarize_changed)
        self.downsample_spinbox.valueChanged.connect(self._on_volume_changed)
        self.compute_button.clicked.connect(self.compute_masks)
        self.finish_button.clicked.connect(self.finish)
        self.index_selector.slider.valueChanged.connect(self._update_plot)
        self.index_selector.play_button.clicked.connect(self._toggle_play)
        self.index_selector.play_timer.timeout.connect(self._next_frame)

    def _create_length_spinbox(self, value_meters: float) -> NoScrollDoubleSpinBox:
        """Create a spinbox holding a length, displayed in microns."""
        spinbox = NoScrollDoubleSpinBox()
        spinbox.setRange(0.0, 1e6)
        spinbox.setDecimals(3)
        spinbox.setSingleStep(0.1)
        spinbox.setValue(value_meters / METERS_PER_MICRON)
        return spinbox

    def _with_label(self, spinbox: QWidget, label: QLabel) -> QWidget:
        """Group a spinbox with the label showing its size in pixels."""
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(spinbox)
        layout.addWidget(label)
        layout.addStretch()
        return container

    # ------------------------------------------------------------------ #
    # Parameter handling
    # ------------------------------------------------------------------ #

    def get_options_from_controls(self):
        """Get a copy of the mask options holding the displayed values."""
        options = type(self.options)(
            shape=self.shape_combo.currentData(),
            sample_thickness=self.thickness_spinbox.value() * METERS_PER_MICRON,
            volume_width=self.width_spinbox.value() * METERS_PER_MICRON,
            binarize=self.binarize_checkbox.isChecked(),
            threshold=self.threshold_spinbox.value(),
            downsample=self.get_downsample_from_controls(),
        )
        return options

    def get_downsample_from_controls(self) -> Optional[int]:
        """Get the downsampling factor set in the gui, or `None` for auto."""
        value = self.downsample_spinbox.value()
        return None if value == AUTOMATIC_DOWNSAMPLE else value

    def _on_volume_changed(self):
        """Handle an edit of the volume shape or size.

        The displayed masks no longer correspond to the volume that is
        set in the GUI, so they are discarded and have to be recomputed
        before they can be stored in the projections object.
        """
        self._update_pixel_labels()
        if self.path_lengths is not None:
            self.path_lengths = None
            self._clear_display()
        self._set_display_enabled(False)

    def _update_pixel_labels(self):
        """Show the volume dimensions in pixels next to the spinboxes."""
        pixel_size = self.projections.pixel_size
        width_pixels = int(np.ceil(self.width_spinbox.value() * METERS_PER_MICRON / pixel_size))
        thickness_pixels = int(
            np.ceil(self.thickness_spinbox.value() * METERS_PER_MICRON / pixel_size)
        )
        self.width_pixel_label.setText(f"= {width_pixels} pixels")
        self.thickness_pixel_label.setText(f"= {thickness_pixels} pixels")
        downsample = get_mask_downsample_factor(
            self.get_downsample_from_controls(),
            self.projections.size,
            [width_pixels, width_pixels, thickness_pixels],
        )
        self.downsample_label.setText(
            f"= edges placed to within about {downsample} pixels"
        )

    # ------------------------------------------------------------------ #
    # Mask calculation and display
    # ------------------------------------------------------------------ #

    def compute_masks(self):
        """Forward project the volume and display the resulting masks."""
        self.options = self.get_options_from_controls()
        self.projections.options.masks_from_volume_size = self.options
        wrapped_func = loading_bar_wrapper("Computing masks from volume size...", True)(
            self.projections.get_masks_from_volume_size
        )
        self.path_lengths = wrapped_func(return_path_lengths=True)
        self._set_display_enabled(True)
        self._update_plot(initial=True)

    def _on_threshold_changed(self):
        """Redraw the masks when the threshold is changed."""
        self._update_plot()

    def _on_binarize_changed(self, binarize: bool):
        """Redraw the masks when the binarization is toggled.

        The path lengths do not depend on the binarization, so the masks
        do not have to be recomputed.
        """
        self.threshold_spinbox.setEnabled(binarize)
        self._update_plot()

    def _toggle_play(self):
        """Start or stop cycling through the projections."""
        if self._playing:
            self.index_selector.play_timer.stop()
            self.index_selector.play_button.setText("Play")
        else:
            self.index_selector.play_timer.start()
            self.index_selector.play_button.setText("Pause")
        self._playing = not self._playing

    def _next_frame(self):
        """Advance the displayed projection by one."""
        slider = self.index_selector.slider
        slider.setValue((slider.value() + 1) % self.projections.n_projections)

    def _set_display_enabled(self, enabled: bool):
        """Enable the mask display controls once masks are available."""
        self.index_selector.setEnabled(enabled)
        self.finish_button.setEnabled(enabled)

    def _clear_display(self):
        """Remove the displayed masks."""
        if self._playing:
            self._toggle_play()
        empty_image = np.zeros(self.projections.size)
        for img in (
            self.pg_canvas.img_mask,
            self.pg_canvas.img_masked,
            self.pg_canvas.img_inv,
        ):
            img.setImage(empty_image)

    def _update_plot(self, value: Optional[int] = None, *, initial: bool = False):
        """Refresh the displayed masks for the selected projection."""
        if self.path_lengths is None:
            return
        if value is None:
            value = self.index_selector.slider.value()
        self.pg_canvas.update_mask_plot(
            self.path_lengths,
            self.projections.data,
            idx=value,
            threshold=self.threshold_spinbox.value(),
            binarize=self.binarize_checkbox.isChecked(),
        )
        if initial:
            for img in (
                self.pg_canvas.img_mask,
                self.pg_canvas.img_masked,
                self.pg_canvas.img_inv,
            ):
                img.setImage(img.image, autoLevels=True)

    # ------------------------------------------------------------------ #
    # Finish
    # ------------------------------------------------------------------ #

    def finish(self):
        """Store the binary masks and options in the projections object."""
        self.index_selector.play_timer.stop()
        # The volume parameters cannot have changed since the masks were
        # computed, so only the controls that act on the stored path
        # lengths need to be updated.
        options = self.options
        options.binarize = self.binarize_checkbox.isChecked()
        options.threshold = self.threshold_spinbox.value()
        self.projections.options.masks_from_volume_size = options
        if options.binarize:
            self.projections.masks = clip_masks(self.path_lengths, options.threshold)
        else:
            self.projections.masks = self.path_lengths
        self.projections.mask_source = MaskSource.VOLUME_SIZE

        # Release the large array held by this widget so that the
        # projections object holds the only reference to the masks.
        self.path_lengths = None

        self.masks_created.emit(self.projections.masks)
        self.close()


@switch_to_matplotlib_qt_backend
def launch_volume_size_mask_builder(
    projections: "p.Projections",
    wait_until_closed: bool = False,
) -> VolumeSizeMaskBuilder:
    """
    Launch the GUI for interactively building masks from the size of the
    reconstructed volume. The volume width and sample thickness are
    initialized from the projection options, and the masks are computed
    by forward projecting a volume of that size through the laminography
    geometry. The masks will be stored in the `masks` attribute of the
    `projections` input argument.

    Args:
        projections (Projections): Projections object to create masks
            for.
        wait_until_closed (bool): If `True`, the application starts a
            blocking call until the GUI window is closed.

    Returns:
        VolumeSizeMaskBuilder widget instance.

    Example:
        Launch the mask creation
        GUI::

            gui = pyxalign.gui.launch_volume_size_mask_builder(task.phase_projections)

        Next, view the masks using the `ProjectionViewer` gui::

            projections_gui = pyxalign.gui.launch_projection_viewer(task.phase_projections)
    """
    app = QApplication.instance() or QApplication([])
    gui = VolumeSizeMaskBuilder(projections)
    center_window_on_screen(gui, width_fraction=0.75, height_fraction=0.75)
    gui.setAttribute(Qt.WA_DeleteOnClose)
    gui.show()
    if wait_until_closed:
        app.exec_()
    return gui
