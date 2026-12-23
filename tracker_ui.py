"""Tk desktop interface for source selection, calibration, and tracking."""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from tkinter import BooleanVar, Event, StringVar, Tk, filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

from court_geometry import _fit_homography
from tracker_config import (
    BASKET_X,
    BASKET_Y,
    CALIBRATION_MARKER_RADIUS,
    COURT_LANDMARKS,
    FINISHED_STATUSES,
    HOOP_BOX_HANDLE_RADIUS,
    MAX_PREVIEW_SIZE,
    MIN_HOOP_BOX_SIZE,
    MODEL_WEIGHTS_PATH,
    POSE_MODEL_WEIGHTS_PATH,
    PROJECT_DIR,
    SHOT_COOLDOWN_DEFAULT_FRAMES,
    THREE_POINT_CORNER_Y_PX,
    THREE_POINT_RADIUS_PX,
    WHITE,
    ProcessingRun,
)
from tracker_engine import (
    ShotTracker,
    _available_webcams,
    _open_camera,
    _read_frame_with_retries,
    run_capture,
)
from tracker_render import (
    _draw_calibration_guides,
    _draw_hoop_box,
    _draw_markers,
    _draw_zoom_inset,
    _drag_hoop_box,
    _hoop_box_handles,
    _persist_shot_chart,
    put_text,
)

def _photo_fitted_to(label: ttk.Label, frame: np.ndarray, padding: int = 16) -> ImageTk.PhotoImage:
    """Scale a BGR image to fit inside a label, preserving its aspect ratio."""
    height, width = frame.shape[:2]
    scale = min(
        max(1, label.winfo_width() - padding) / width,
        max(1, label.winfo_height() - padding) / height,
    )
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if size != (width, height):
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))


class BasketballTrackerDesktop:
    def __init__(self, root: Tk) -> None:
        self.root = root
        self.root.title("Basketball Shot & Score Tracker")
        self.root.geometry("1900x1000")
        self.root.minsize(1450, 760)

        self.source_type = StringVar(value="Video")
        self.video_path = StringVar(value="")
        self.camera_index = StringVar(value="0")
        self.shot_cooldown_frames = StringVar(value=str(SHOT_COOLDOWN_DEFAULT_FRAMES))
        self.status = StringVar(value="Choose a video or webcam to begin.")
        self.loop_video = BooleanVar(value=True)
        self.blur_faces = BooleanVar(value=True)
        self.show_bounding_boxes = BooleanVar(value=False)
        self.show_keypoints = BooleanVar(value=False)
        self.show_confidence = BooleanVar(value=False)
        self.confidence = 0.70
        self.max_detections = 5

        # Calibration uses five court landmarks and a movable rim box in frame pixels.
        self.frame: np.ndarray | None = None
        self.frame_size: tuple[int, int] | None = None
        self.markers: np.ndarray | None = None
        self.hoop_box: tuple[int, int, int, int] | None = None
        self.calibration_source_key: tuple[str, str] | None = None
        self.calibration_backup: tuple[
            np.ndarray | None, tuple[int, int, int, int] | None, tuple[str, str] | None
        ] | None = None
        self.calibrating = False
        self.marker_drag_index: int | None = None
        self.hoop_box_drag_mode: str | None = None
        self.hoop_box_drag_start: tuple[float, float] | None = None
        self.hoop_box_drag_original: tuple[int, int, int, int] | None = None
        self.zoom_marker_index = 0
        self.display_scale = 1.0
        self.calibration_display_offset = (0, 0)
        self.calibration_render_size = (0, 0)

        # Processing
        self.run: ProcessingRun | None = None
        self.worker: threading.Thread | None = None
        self.model: YOLO | None = None
        self.pose_model: YOLO | None = None
        self.closing = False

        # Display
        self.video_photo: ImageTk.PhotoImage | None = None
        self.chart_photo: ImageTk.PhotoImage | None = None
        self.displayed_frame: np.ndarray | None = None
        self.displayed_chart: np.ndarray | None = None
        self.displayed_chart_version: int | None = None
        self.chart_render_size = (0, 0)
        self.diagnostic_count = 0

        self._build_controls()
        self._refresh_source_controls()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(30, self._poll_processing)

    # -- layout ------------------------------------------------------------ #

    def _build_controls(self) -> None:
        workspace = ttk.Panedwindow(self.root, orient="horizontal")
        workspace.pack(fill="both", expand=True, padx=10, pady=10)
        container = ttk.Frame(workspace, padding=10, width=500)
        container.pack_propagate(False)
        workspace.add(container, weight=0)
        self.preview_label = self._add_display_panel(
            workspace, "Processed video", "Processed video will appear here when tracking starts.", 3
        )
        self.chart_label = self._add_display_panel(
            workspace, "Shot chart", "Shot chart will appear here when tracking starts.", 2
        )
        self.preview_label.bind("<ButtonPress-1>", self._calibration_mouse_down)
        self.preview_label.bind("<B1-Motion>", self._calibration_mouse_move)
        self.preview_label.bind("<ButtonRelease-1>", self._calibration_mouse_up)
        self.preview_label.bind("<Configure>", self._calibration_preview_resized)
        self.chart_label.bind("<Configure>", self._chart_preview_resized)

        ttk.Label(container, text="Basketball Shot & Score Tracker", font=("Segoe UI", 16, "bold")).pack(
            anchor="w", pady=(0, 12)
        )
        ttk.Label(
            container,
            text=(
                "Choose a source, calibrate the court, then start tracking. "
                "Live video and the shot chart appear beside these controls."
            ),
            wraplength=460,
        ).pack(anchor="w", pady=(0, 14))

        # Source
        source_frame = ttk.LabelFrame(container, text="Video source", padding=10)
        source_frame.pack(fill="x", pady=5)
        self.source_radios = []
        for column, (text, value) in enumerate((("Video file", "Video"), ("Webcam", "Webcam"))):
            radio = ttk.Radiobutton(
                source_frame,
                text=text,
                variable=self.source_type,
                value=value,
                command=self._refresh_source_controls,
            )
            radio.grid(row=0, column=column, sticky="w", padx=(18 if column else 0, 0))
            self.source_radios.append(radio)

        self.video_row = ttk.Frame(source_frame)
        self.video_row.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.video_row.columnconfigure(0, weight=1)
        self.video_entry = ttk.Entry(self.video_row, textvariable=self.video_path)
        self.video_entry.grid(row=0, column=0, sticky="ew")
        self.browse_button = ttk.Button(self.video_row, text="Browse...", command=self._browse_video)
        self.browse_button.grid(row=0, column=1, padx=(8, 0))

        self.camera_row = ttk.Frame(source_frame)
        self.camera_row.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        ttk.Label(self.camera_row, text="Camera index:").pack(side="left")
        # Cameras are probed only when Webcam is selected, so startup stays fast.
        self.camera_combo = ttk.Combobox(
            self.camera_row, textvariable=self.camera_index, values=(), state="readonly", width=8
        )
        self.camera_combo.pack(side="left", padx=(8, 0))

        # Tracking options
        options = ttk.LabelFrame(container, text="Tracking options", padding=10)
        options.pack(fill="x", pady=5)
        options.columnconfigure(1, weight=1)
        ttk.Label(options, text="Minimum frames between shots:").grid(row=0, column=0, sticky="w")
        self.shot_cooldown_spinbox = ttk.Spinbox(
            options,
            from_=1,
            to=600,
            increment=1,
            textvariable=self.shot_cooldown_frames,
            width=8,
        )
        self.shot_cooldown_spinbox.grid(row=0, column=1, sticky="w", padx=8)

        self.confidence_scale, self.confidence_value = self._add_scale(
            options, 1, "Detection confidence:", 0.01, 0.95, self.confidence, self._set_confidence
        )
        self.max_detections_scale, self.max_detections_value = self._add_scale(
            options, 2, "Maximum detections per frame:", 1, 20, self.max_detections, self._set_max_detections
        )

        self.option_checkboxes = []
        for row, (text, variable) in enumerate(
            (
                ("Blur faces", self.blur_faces),
                ("Show bounding boxes", self.show_bounding_boxes),
                ("Show pose keypoints and skeleton", self.show_keypoints),
                ("Show confidence scores", self.show_confidence),
            ),
            start=3,
        ):
            checkbox = ttk.Checkbutton(options, text=text, variable=variable)
            checkbox.grid(row=row, column=0, columnspan=3, sticky="w")
            self.option_checkboxes.append(checkbox)
        ttk.Label(
            options,
            text="Face blur and pose overlays can reduce processing speed.",
            wraplength=430,
        ).grid(row=7, column=0, columnspan=3, sticky="w", pady=(2, 0))

        # Calibration
        calibration = ttk.LabelFrame(container, text="1. Calibrate the court", padding=10)
        calibration.pack(fill="x", pady=5)
        ttk.Label(
            calibration,
            text=(
                "Drag the markers in the preview, then confirm:\n"
                "  1 – top of the three-point arc\n"
                "  2, 3 – where the arc meets the corner-three lines\n"
                "  4, 5 – where the corner-three lines meet the baseline\n"
                "        (4 on the same side as 2, 5 on the same side as 3)\n"
                "Move the yellow hoop box over the rim; drag its handles to resize."
            ),
            justify="left",
            wraplength=490,
        ).pack(anchor="w", pady=(0, 6))
        calibration_buttons = ttk.Frame(calibration)
        calibration_buttons.pack(fill="x")
        self.calibrate_button = ttk.Button(
            calibration_buttons, text="Calibrate / adjust markers", command=self._calibrate
        )
        self.calibrate_button.pack(fill="x", pady=(0, 4))
        self.reset_markers_button = ttk.Button(
            calibration_buttons, text="Reset markers", command=self._reset_markers, state="disabled"
        )
        self.reset_markers_button.pack(fill="x", pady=(0, 4))
        self.cancel_calibration_button = ttk.Button(
            calibration_buttons, text="Cancel", command=self._cancel_calibration
        )
        self.calibration_status = ttk.Label(calibration, text="Not calibrated")
        self.calibration_status.pack(anchor="w", pady=(6, 0))

        # Run controls
        self.start_button = ttk.Button(
            container, text="Start tracking", command=self._start_tracking, state="disabled"
        )
        self.start_button.pack(fill="x", pady=(8, 4))
        self.stop_button = ttk.Button(
            container, text="Stop processing", command=self._stop_tracking, state="disabled"
        )
        self.stop_button.pack(fill="x", pady=4)
        self.loop_checkbox = ttk.Checkbutton(
            container, text="Loop video files during processing", variable=self.loop_video
        )
        self.loop_checkbox.pack(anchor="w", pady=(4, 8))

        ttk.Label(container, textvariable=self.status, wraplength=500).pack(anchor="w", pady=(4, 6))
        ttk.Label(container, text="Shot location diagnostics").pack(anchor="w")
        self.diagnostics = ttk.Treeview(container, columns=("attempt", "details"), show="headings", height=8)
        self.diagnostics.heading("attempt", text="Attempt")
        self.diagnostics.heading("details", text="Location / chart result")
        self.diagnostics.column("attempt", width=75, stretch=False)
        self.diagnostics.column("details", width=430)
        self.diagnostics.pack(fill="both", expand=True, pady=(4, 0))

    @staticmethod
    def _add_display_panel(workspace: ttk.Panedwindow, title: str, placeholder: str, weight: int) -> ttk.Label:
        section = ttk.LabelFrame(workspace, text=title, padding=8)
        section.rowconfigure(0, weight=1)
        section.columnconfigure(0, weight=1)
        workspace.add(section, weight=weight)
        label = ttk.Label(section, text=placeholder, anchor="center", justify="center")
        label.grid(row=0, column=0, sticky="nsew")
        return label

    @staticmethod
    def _add_scale(parent, row, text, from_, to, initial, command) -> tuple[ttk.Scale, ttk.Label]:
        ttk.Label(parent, text=text).grid(row=row, column=0, sticky="w")
        value_label = ttk.Label(parent, text=f"{initial:.2f}" if isinstance(initial, float) else str(initial))
        value_label.grid(row=row, column=2, sticky="e")
        scale = ttk.Scale(parent, from_=from_, to=to)
        scale.set(initial)
        scale.configure(command=command)  # after set(), so the callback can't fire early
        scale.grid(row=row, column=1, sticky="ew", padx=8)
        return scale, value_label

    def _set_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for widget in (
            *self.source_radios,
            self.video_entry,
            self.browse_button,
            self.camera_combo,
            self.shot_cooldown_spinbox,
            self.confidence_scale,
            self.max_detections_scale,
            *self.option_checkboxes,
            self.calibrate_button,
            self.loop_checkbox,
        ):
            widget.configure(state=state)
        if enabled:
            self.camera_combo.configure(state="readonly")

    def _update_start_button(self) -> None:
        ready = (
            not self.calibrating
            and self.run is None
            and self.markers is not None
            and self.hoop_box is not None
            and self.calibration_source_key is not None
        )
        self.start_button.configure(state="normal" if ready else "disabled")

    # -- source selection -------------------------------------------------- #

    @staticmethod
    def _available_cameras() -> list[str]:
        try:
            return [str(index) for index in _available_webcams()]
        except cv2.error as error:
            print(f"Could not enumerate webcams: {error}")
            return []

    def _refresh_source_controls(self) -> None:
        if self.source_type.get() == "Video":
            self.camera_row.grid_remove()
            self.video_row.grid()
        else:
            self.video_row.grid_remove()
            self.camera_row.grid()
            if not self.camera_combo["values"]:
                self.camera_combo["values"] = self._available_cameras()
        self._invalidate_calibration()

    def _set_confidence(self, value: str) -> None:
        self.confidence = float(value)
        self.confidence_value.configure(text=f"{self.confidence:.2f}")

    def _set_max_detections(self, value: str) -> None:
        self.max_detections = max(1, round(float(value)))
        self.max_detections_value.configure(text=str(self.max_detections))

    def _browse_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose a video",
            filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv"), ("All files", "*.*")],
        )
        if path:
            self.video_path.set(path)
            self._invalidate_calibration()

    def _source_key(self) -> tuple[str, str]:
        if self.source_type.get() == "Video":
            source_value = str(Path(self.video_path.get()).resolve())
        else:
            source_value = self.camera_index.get()
        return self.source_type.get(), source_value

    def _read_preview(self) -> tuple[np.ndarray, tuple[int, int]] | None:
        is_video = self.source_type.get() == "Video"
        if is_video:
            video = Path(self.video_path.get())
            if not video.is_file():
                messagebox.showerror("Video not selected", "Choose a valid video file first.")
                return None
            capture = cv2.VideoCapture(str(video))
        else:
            try:
                capture = _open_camera(int(self.camera_index.get()))
            except ValueError:
                messagebox.showerror("Invalid camera", "Choose a valid camera index.")
                return None

        try:
            if not capture.isOpened():
                messagebox.showerror("Source unavailable", "Could not open the selected video source.")
                return None
            ok, frame = capture.read() if is_video else _read_frame_with_retries(capture)
            if not ok or frame is None:
                messagebox.showerror("No video frame", "Could not read a frame from the selected source.")
                return None
        finally:
            capture.release()

        height, width = frame.shape[:2]
        scale = min(1.0, MAX_PREVIEW_SIZE[0] / width, MAX_PREVIEW_SIZE[1] / height)
        if scale < 1.0:
            frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        return frame, (frame.shape[1], frame.shape[0])

    # -- calibration ------------------------------------------------------- #

    def _default_markers(self, width: int, height: int) -> np.ndarray:
        """Starting positions: the real court shape seen face-on, so the guide
        line passes through every marker before the user drags anything.

        Baseline along the top, arc opening downwards.
        """
        scale = min(
            0.6 * height / (BASKET_X + THREE_POINT_RADIUS_PX),  # baseline to arc top
            0.4 * width / THREE_POINT_CORNER_Y_PX,  # corner to corner
        )
        x = width / 2 - (COURT_LANDMARKS[:, 1] - BASKET_Y) * scale
        y = 0.2 * height + COURT_LANDMARKS[:, 0] * scale
        return np.column_stack((x, y)).astype(np.float32)

    def _default_hoop_box(self, width: int, height: int) -> tuple[int, int, int, int]:
        scale = min(
            0.6 * height / (BASKET_X + THREE_POINT_RADIUS_PX),
            0.4 * width / THREE_POINT_CORNER_Y_PX,
        )
        center_x = width / 2
        center_y = 0.2 * height + BASKET_X * scale
        box_width = max(MIN_HOOP_BOX_SIZE, round(width * 0.05))
        box_height = max(MIN_HOOP_BOX_SIZE, round(height * 0.035))
        x1 = int(np.clip(round(center_x - box_width / 2), 0, width - box_width))
        y1 = int(np.clip(round(center_y - box_height / 2), 0, height - box_height))
        return x1, y1, x1 + box_width, y1 + box_height

    def _set_calibration_ui(self, active: bool) -> None:
        """Switch the control panel into or out of marker-adjustment mode."""
        self._set_controls_enabled(not active)
        self.calibrate_button.configure(
            text="Confirm marker locations" if active else "Calibrate / adjust markers",
            state="normal",
        )
        self.reset_markers_button.configure(state="normal" if active else "disabled")
        if active:
            self.cancel_calibration_button.pack(fill="x", pady=(0, 4))
        else:
            self.cancel_calibration_button.pack_forget()
        self._update_start_button()

    def _invalidate_calibration(self) -> None:
        self.calibrating = False
        self.frame = None
        self.frame_size = None
        self.markers = None
        self.hoop_box = None
        self.calibration_source_key = None
        self.calibration_status.configure(text="Not calibrated")
        self._set_calibration_ui(False)
        self._clear_video("Choose a source and calibrate the court.")
        self._clear_chart("Choose a source and calibrate the court.")

    def _calibrate(self) -> None:
        if self.calibrating:
            self._confirm_calibration()
            return
        source_key = self._source_key()
        preview = self._read_preview()
        if preview is None:
            return
        keep_markers = (
            self.markers is not None
            and self.hoop_box is not None
            and self.calibration_source_key == source_key
            and self.frame_size == preview[1]
        )
        self.calibration_backup = (
            None if self.markers is None else self.markers.copy(),
            self.hoop_box,
            self.calibration_source_key,
        )
        self.frame, self.frame_size = preview
        if not keep_markers:
            self.markers = self._default_markers(*self.frame_size)
            self.hoop_box = self._default_hoop_box(*self.frame_size)
        self.marker_drag_index = None
        self.hoop_box_drag_mode = None
        self.zoom_marker_index = 0
        self.calibrating = True
        self._set_calibration_ui(True)
        self.calibration_status.configure(text="Adjust markers in the preview")
        self.status.set(
            "Place markers 1–5 on the court landmarks, then move and resize the yellow rim box."
        )
        self.root.update_idletasks()
        self._show_calibration_preview()

    def _confirm_calibration(self) -> None:
        if self.markers is None or _fit_homography(self.markers) is None:
            messagebox.showerror("Invalid court calibration", "Place all five court markers on distinct landmarks.")
            return
        if self.hoop_box is None:
            messagebox.showerror("Hoop box required", "Move the yellow hoop box over the rim before confirming.")
            return
        self.calibration_source_key = self._source_key()
        self._end_calibration("Markers saved", "Court calibration saved. Start tracking when ready.")
        self._clear_video("Calibration complete. Start tracking when ready.")

    def _cancel_calibration(self) -> None:
        if not self.calibrating:
            return
        if self.calibration_backup is not None:
            self.markers, self.hoop_box, self.calibration_source_key = self.calibration_backup
        calibrated = self.calibration_source_key is not None
        self._end_calibration("Markers saved" if calibrated else "Not calibrated", "Calibration cancelled.")
        self._clear_video("Calibration cancelled.")

    def _end_calibration(self, calibration_text: str, status_text: str) -> None:
        self.calibrating = False
        self.marker_drag_index = None
        self.hoop_box_drag_mode = None
        self.hoop_box_drag_start = None
        self.hoop_box_drag_original = None
        self.calibration_backup = None
        self.calibration_status.configure(text=calibration_text)
        self._set_calibration_ui(False)
        self.status.set(status_text)

    def _reset_markers(self) -> None:
        if not self.calibrating or self.frame_size is None:
            return
        self.markers = self._default_markers(*self.frame_size)
        self.hoop_box = self._default_hoop_box(*self.frame_size)
        self.zoom_marker_index = 0
        self.marker_drag_index = None
        self.hoop_box_drag_mode = None
        self._show_calibration_preview()

    def _render_calibration(self) -> np.ndarray:
        assert self.frame is not None and self.markers is not None and self.hoop_box is not None
        label_w, label_h = self.preview_label.winfo_width(), self.preview_label.winfo_height()
        height, width = self.frame.shape[:2]
        scale = min(1.0, max(1, label_w - 20) / width, max(1, label_h - 20) / height)
        display_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        self.display_scale = scale
        self.calibration_display_offset = ((label_w - display_size[0]) // 2, (label_h - display_size[1]) // 2)
        self.calibration_render_size = (label_w, label_h)

        image = cv2.resize(
            self.frame, display_size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        )
        _draw_calibration_guides(image, self.markers, scale)
        _draw_markers(image, self.markers * scale)
        _draw_hoop_box(image, self.hoop_box, scale)
        put_text(image, "Drag markers; move the yellow box or its handles", (12, 24), 0.6, WHITE, 2)
        _draw_zoom_inset(image, self.frame, self.markers, self.zoom_marker_index)
        return image

    def _show_calibration_preview(self) -> None:
        if not self.calibrating:
            return
        image = self._render_calibration()
        self.video_photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        self.preview_label.configure(image=self.video_photo, text="")

    def _calibration_preview_resized(self, _event: Event) -> None:
        size = (self.preview_label.winfo_width(), self.preview_label.winfo_height())
        if self.calibrating and min(size) > 1 and size != self.calibration_render_size:
            self._show_calibration_preview()

    def _event_to_frame(self, event: Event) -> tuple[float, float]:
        return (
            (event.x - self.calibration_display_offset[0]) / self.display_scale,
            (event.y - self.calibration_display_offset[1]) / self.display_scale,
        )

    def _calibration_mouse_down(self, event: Event) -> None:
        if not self.calibrating or self.markers is None or self.hoop_box is None:
            return
        point = np.asarray(self._event_to_frame(event))
        distances = np.linalg.norm(self.markers - point, axis=1)
        index = int(np.argmin(distances))
        marker_hit = distances[index] * self.display_scale <= 2 * CALIBRATION_MARKER_RADIUS

        handle_distances = {
            name: math.dist(position, point) * self.display_scale
            for name, position in _hoop_box_handles(self.hoop_box).items()
        }
        handle = min(handle_distances, key=handle_distances.get)
        if handle_distances[handle] <= 2 * HOOP_BOX_HANDLE_RADIUS and (
            not marker_hit or handle_distances[handle] <= distances[index] * self.display_scale
        ):
            self.marker_drag_index = None
            self.hoop_box_drag_mode = handle
            self.hoop_box_drag_start = (float(point[0]), float(point[1]))
            self.hoop_box_drag_original = self.hoop_box
            self._calibration_mouse_move(event)
        elif marker_hit:
            self.marker_drag_index = index
            self.hoop_box_drag_mode = None
            self.zoom_marker_index = index
            self._calibration_mouse_move(event)
        else:
            x, y = point
            x1, y1, x2, y2 = self.hoop_box
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.marker_drag_index = None
                self.hoop_box_drag_mode = "move"
                self.hoop_box_drag_start = (float(x), float(y))
                self.hoop_box_drag_original = self.hoop_box

    def _calibration_mouse_move(self, event: Event) -> None:
        if not self.calibrating or self.frame is None:
            return
        height, width = self.frame.shape[:2]
        x, y = self._event_to_frame(event)
        if self.hoop_box_drag_mode is not None and self.hoop_box_drag_start is not None:
            assert self.hoop_box_drag_original is not None
            dx = x - self.hoop_box_drag_start[0]
            dy = y - self.hoop_box_drag_start[1]
            self.hoop_box = _drag_hoop_box(
                self.hoop_box_drag_original,
                self.hoop_box_drag_mode,
                (dx, dy),
                width,
                height,
            )
        elif self.marker_drag_index is not None and self.markers is not None:
            self.markers[self.marker_drag_index] = (
                np.clip(x, 0, width - 1),
                np.clip(y, 0, height - 1),
            )
        else:
            return
        self._show_calibration_preview()

    def _calibration_mouse_up(self, _event: Event) -> None:
        self.marker_drag_index = None
        self.hoop_box_drag_mode = None
        self.hoop_box_drag_start = None
        self.hoop_box_drag_original = None

    # -- processing -------------------------------------------------------- #

    def _start_tracking(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        if (
            self.frame_size is None
            or self.markers is None
            or self.hoop_box is None
            or self.calibration_source_key is None
        ):
            messagebox.showwarning("Calibrate first", "Calibrate the court and hoop before tracking.")
            return
        if self.calibration_source_key != self._source_key():
            messagebox.showwarning(
                "Calibration needs updating",
                "The video source changed. Recalibrate before tracking.",
            )
            self._invalidate_calibration()
            return
        try:
            cooldown_frames = int(self.shot_cooldown_frames.get())
        except ValueError:
            messagebox.showerror("Invalid shot cooldown", "Enter a whole number from 1 to 600 frames.")
            return
        if not 1 <= cooldown_frames <= 600:
            messagebox.showerror("Invalid shot cooldown", "Enter a whole number from 1 to 600 frames.")
            return
        for path, description in ((MODEL_WEIGHTS_PATH, "Model"), (POSE_MODEL_WEIGHTS_PATH, "Pose model")):
            if not path.is_file():
                messagebox.showerror("Missing model", f"{description} not found: {path}")
                return

        video_source = self.source_type.get() == "Video"
        run = ProcessingRun(
            chart_path=PROJECT_DIR
            / f"cv_shot_chart_{time.strftime('%Y%m%d_%H%M%S')}.png",
            source=self.calibration_source_key[1] if video_source else int(self.camera_index.get()),
            video_source=video_source,
            loop_video=bool(self.loop_video.get()),
            frame_size=self.frame_size,
            confidence=self.confidence,
            max_detections=self.max_detections,
            shot_cooldown_frames=cooldown_frames,
            blur_faces=self.blur_faces.get(),
            show_bounding_boxes=self.show_bounding_boxes.get(),
            show_keypoints=self.show_keypoints.get(),
            show_confidence=self.show_confidence.get(),
            landmarks=self.markers.copy(),
            hoop_box=self.hoop_box,
        )
        self.run = run
        self._set_controls_enabled(False)
        self._update_start_button()
        self.stop_button.configure(state="normal")
        self.diagnostics.delete(*self.diagnostics.get_children())
        self.diagnostic_count = 0
        self.displayed_chart_version = None
        _persist_shot_chart(run, [])
        self.status.set("Starting...")
        # Models load on the worker thread so the window stays responsive.
        self.worker = threading.Thread(target=self._processing_worker, args=(run,), daemon=True)
        self.worker.start()

    def _load_models(self) -> tuple[YOLO, YOLO]:
        if self.model is None:
            self.model = YOLO(str(MODEL_WEIGHTS_PATH))
        if self.pose_model is None:
            pose_model = YOLO(str(POSE_MODEL_WEIGHTS_PATH))
            if pose_model.task != "pose":
                raise ValueError(f"Expected a pose model, got task {pose_model.task!r}.")
            self.pose_model = pose_model
        return self.model, self.pose_model

    def _processing_worker(self, run: ProcessingRun) -> None:
        capture = None
        try:
            with run.lock:
                run.status = "Loading YOLO models"
            model, pose_model = self._load_models()
            tracker = ShotTracker(run, model, pose_model)
            capture = cv2.VideoCapture(run.source) if run.video_source else _open_camera(run.source)
            if not capture.isOpened():
                raise RuntimeError("Could not open the selected video source.")
            with run.lock:
                run.status = "Running"
            run_capture(capture, tracker, run)
            with run.lock:
                run.status = "Stopped" if run.stop_event.is_set() else "Completed"
        except Exception as error:
            with run.lock:
                run.status = "Failed"
                run.error = f"{type(error).__name__}: {error}"
        finally:
            if capture is not None:
                capture.release()

    def _stop_tracking(self) -> None:
        if self.run is not None:
            self.run.stop_event.set()
            self._clear_video("Processing stopped.")
            self.stop_button.configure(state="disabled")
            self.status.set("Stopping after the current frame...")

    def _poll_processing(self) -> None:
        run = self.run
        if run is not None:
            with run.lock:
                frame = run.latest_frame
                chart, chart_version = run.chart_image, run.chart_version
                status, error = run.status, run.error
                warnings = list(run.warnings)
                new_diagnostics = run.shot_diagnostics[self.diagnostic_count :]
            finished = status in FINISHED_STATUSES

            if not finished and not run.stop_event.is_set() and frame is not None and frame is not self.displayed_frame:
                self._show_video(frame)
            # Always show the newest chart, including the final one after the run ends.
            if chart is not None and chart_version != self.displayed_chart_version:
                self._show_chart(chart)
                self.displayed_chart_version = chart_version
            for attempt, details in new_diagnostics:
                self.diagnostics.insert("", "end", values=(attempt, details))
            self.diagnostic_count += len(new_diagnostics)

            if error:
                self.status.set(f"Processing failed: {error}")
                messagebox.showerror("Processing failed", error)
                self._finish_run()
            elif finished:
                summary = " ".join(warnings) if warnings else f"Chart saved to {run.chart_path}"
                self.status.set(f"{status}. {summary}")
                self._finish_run()
            else:
                self.status.set(f"Processing status: {status}")

        if self.closing and (self.worker is None or not self.worker.is_alive()):
            self.root.destroy()
            return
        self.root.after(30, self._poll_processing)

    def _finish_run(self) -> None:
        stopped = self.run is not None and self.run.stop_event.is_set()
        self._clear_video("Processing stopped." if stopped else "Processing finished.")
        self.run = None
        self.worker = None
        self.stop_button.configure(state="disabled")
        self._set_controls_enabled(True)
        self._update_start_button()

    # -- display ----------------------------------------------------------- #

    def _show_video(self, frame: np.ndarray) -> None:
        self.video_photo = _photo_fitted_to(self.preview_label, frame)
        self.preview_label.configure(image=self.video_photo, text="")
        self.displayed_frame = frame

    def _show_chart(self, chart: np.ndarray) -> None:
        self.chart_photo = _photo_fitted_to(self.chart_label, chart)
        self.chart_label.configure(image=self.chart_photo, text="")
        self.displayed_chart = chart
        self.chart_render_size = (self.chart_label.winfo_width(), self.chart_label.winfo_height())

    def _chart_preview_resized(self, event: Event) -> None:
        size = (event.width, event.height)
        if self.displayed_chart is not None and min(size) > 1 and size != self.chart_render_size:
            self._show_chart(self.displayed_chart)

    def _clear_video(self, message: str) -> None:
        self.preview_label.configure(image="", text=message)
        self.video_photo = None
        self.displayed_frame = None

    def _clear_chart(self, message: str) -> None:
        self.chart_label.configure(image="", text=message)
        self.chart_photo = None
        self.displayed_chart = None
        self.displayed_chart_version = None
        self.chart_render_size = (0, 0)

    def _on_close(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.closing = True
            if self.run is not None:
                self.run.stop_event.set()
            self.status.set("Waiting for the current frame to finish before closing...")
            return
        self.root.destroy()


def main() -> None:
    root = Tk()
    BasketballTrackerDesktop(root)
    root.mainloop()


if __name__ == "__main__":
    main()