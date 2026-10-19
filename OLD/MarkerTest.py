from pathlib import Path

import cv2


VIDEO_PATH = Path(__file__).resolve().parent / "videos/clarinVideo14.mp4"
OUTPUT_PATH = Path(__file__).resolve().parent / "MarkerTestOutput.mp4"
MARKER_COUNT = 7
MAX_DISPLAY_WIDTH = 1280
MAX_DISPLAY_HEIGHT = 720


def draw_markers(frame, points):
    for index, point in enumerate(points):
        cv2.circle(frame, point, 9, (0, 255, 0), -1)
        cv2.circle(frame, point, 12, (255, 255, 255), 2)
        cv2.putText(
            frame,
            str(index + 1),
            (point[0] + 14, point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )
    return frame


def main():
    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    success, first_frame = capture.read()
    if not success:
        capture.release()
        raise RuntimeError(f"Cannot read video: {VIDEO_PATH}")

    height, width = first_frame.shape[:2]
    scale = min(
        1.0,
        MAX_DISPLAY_WIDTH / width,
        MAX_DISPLAY_HEIGHT / height,
    )
    display_size = (int(width * scale), int(height * scale))
    points = []
    selection = {"confirmed": False, "quit": False}
    window = "Select markers - click points, C/Enter: play, R: reset, Q: quit"

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < MARKER_COUNT:
            points.append((x, y))
            print(f"Marker {len(points)}: ({int(x / scale)}, {int(y / scale)})")

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, *display_size)
    cv2.setMouseCallback(window, on_mouse)
    print(
        f"Click {MARKER_COUNT} marker positions, then press C or Enter to play. "
        "Press R to reset or Q to quit."
    )

    while not selection["confirmed"] and not selection["quit"]:
        preview = cv2.resize(first_frame, display_size)
        draw_markers(preview, points)
        cv2.putText(
            preview,
            f"Markers: {len(points)}/{MARKER_COUNT}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        cv2.imshow(window, preview)

        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            points.clear()
        elif key in (ord("c"), 10, 13) and len(points) == MARKER_COUNT:
            selection["confirmed"] = True
        elif key in (ord("q"), 27):
            selection["quit"] = True

    if selection["confirmed"]:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        delay = max(1, int(1000 / fps)) if fps > 0 else 33
        frame = first_frame
        output_points = [
            (int(x / scale), int(y / scale))
            for x, y in points
        ]
        writer = cv2.VideoWriter(
            str(OUTPUT_PATH),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            cv2.destroyAllWindows()
            raise RuntimeError(f"Cannot create output video: {OUTPUT_PATH}")

        frames_written = 0
        try:
            while True:
                annotated_frame = draw_markers(frame.copy(), output_points)
                writer.write(annotated_frame)
                frames_written += 1

                display_frame = cv2.resize(annotated_frame, display_size)
                cv2.imshow(window, display_frame)

                key = cv2.waitKey(delay) & 0xFF
                if key in (ord("q"), 27):
                    print("Stopping early; finalizing the output video.")
                    break
                if key == ord(" "):
                    while True:
                        pause_key = cv2.waitKey(0) & 0xFF
                        if pause_key in (ord(" "), ord("q"), 27):
                            break
                    if pause_key in (ord("q"), 27):
                        print("Stopping early; finalizing the output video.")
                        break

                success, frame = capture.read()
                if not success:
                    break
        finally:
            writer.release()
            if frames_written:
                print(f"Saved {frames_written} frames to {OUTPUT_PATH}")
            else:
                print(f"No frames were saved to {OUTPUT_PATH}")

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
