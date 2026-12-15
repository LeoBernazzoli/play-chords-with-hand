"""Point at a chord with your index finger and it plays.

    camera -> square crop -> MediaPipe -> fingertip (x, y) -> hit test -> synth
     OpenCV      numpy        landmarks      pure math        pure math   audio thread

Keys:  M  chord-set menu: point at a row and hold to pick, M or ESC closes
       S  cycle the instrument sound
       P  switch between hover and pinch triggering
       H  show/hide the hand skeleton
       Q or ESC  quit

Run `python main.py --list-cameras` if the wrong camera opens.
"""

from __future__ import annotations

import argparse
import shlex
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarksConnections,
    RunningMode,
)

from chords import DEFAULT_SONG, SONGS, build_palette
from synth import DEFAULT_TIMBRE, TIMBRES, Synth

# MediaPipe's hand tracking model, not tracked in git. Resolved against this
# file rather than the working directory, so main.py runs from any folder.
MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

# macOS gives OpenCV device indices, never names, and the order shifts when a
# Continuity Camera (an iPhone) connects: it can take index 0 from the built-in
# FaceTime HD camera.
CAMERA_INDEX = 0
CAPTURE_WIDTH, CAPTURE_HEIGHT = 640, 480

INNER_RADIUS_RATIO = 0.17
OUTER_RADIUS_RATIO = 0.47
WEDGE_GAP_DEG = 2.0
ARC_STEPS = 20

# 0 wrist, thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20.
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9

DWELL_FRAMES = 4
PINCH_RATIO = 0.45
RELEASE_TAIL = 0.25

# Menu rows are committed by holding, which needs to be slow enough that
# passing a finger over a row on the way somewhere else does not select it.
MENU_DWELL_FRAMES = 18
MENU_ROW_HEIGHT = 62
MENU_ROW_GAP = 12
MENU_TOP = 100
MENU_BOTTOM_MARGIN = 52
MENU_MIN_ROW_HEIGHT = 30
# Below this the second line of a row has nowhere to go and is dropped.
MENU_NOTE_MIN_HEIGHT = 52

COLOR_IDLE = (90, 90, 90)
COLOR_LABEL = (210, 210, 210)
COLOR_HOVER = (0, 200, 255)
COLOR_ACTIVE = (0, 230, 120)
COLOR_HAND = (220, 120, 60)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX

Point = tuple[int, int]


def center_square(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return np.ascontiguousarray(image[top : top + side, left : left + side])


def build_wheel(width: int, height: int, wedge_count: int) -> dict:
    side = min(width, height)
    inner = int(side * INNER_RADIUS_RATIO)
    outer = int(side * OUTER_RADIUS_RATIO)
    return {
        "center": (width // 2, height // 2),
        "inner": inner,
        "outer": outer,
        "mid": (inner + outer) // 2,
        "wedge_deg": 360.0 / wedge_count,
    }


def polar_from_center(wheel: dict, point: Point) -> tuple[float, float]:
    """Angle clockwise from 12 o'clock, and distance from the centre.

    Screen y grows downward, so arctan2(dx, -dy) puts zero at the top and
    advances the angle the way a clock hand sweeps.
    """
    cx, cy = wheel["center"]
    dx, dy = point[0] - cx, point[1] - cy
    return float(np.degrees(np.arctan2(dx, -dy)) % 360.0), float(np.hypot(dx, dy))


def wedge_at(wheel: dict, point: Point | None) -> int | None:
    """Wedge containing `point`, or None for the rest zone and beyond the ring.

    The hole in the middle is what lets you stop playing without moving your
    hand out of frame.
    """
    if point is None:
        return None
    angle, radius = polar_from_center(wheel, point)
    if not wheel["inner"] <= radius <= wheel["outer"]:
        return None
    wedge_deg = wheel["wedge_deg"]
    # The half-wedge shift centres wedge 0 on 12 o'clock rather than starting it there.
    return int(((angle + wedge_deg / 2.0) % 360.0) // wedge_deg)


def wedge_point(wheel: dict, index: int, radius: float) -> Point:
    """Pixel position at `radius` along the centre line of a wedge."""
    angle = np.radians(index * wheel["wedge_deg"])
    cx, cy = wheel["center"]
    return int(cx + radius * np.sin(angle)), int(cy - radius * np.cos(angle))


def wedge_polygon(wheel: dict, index: int) -> np.ndarray:
    """Ring segment as a closed polygon: out along the outer arc, back along the inner.

    OpenCV has no annulus primitive. An arc stroked at the band width is
    equivalent on paper but renders as a teardrop at this thickness, so the
    outline is built explicitly.
    """
    wedge_deg = wheel["wedge_deg"]
    half = wedge_deg / 2.0
    angles = np.radians(
        np.linspace(
            index * wedge_deg - half + WEDGE_GAP_DEG,
            index * wedge_deg + half - WEDGE_GAP_DEG,
            ARC_STEPS,
        )
    )
    sin, cos = np.sin(angles), np.cos(angles)
    cx, cy = wheel["center"]
    outer = np.stack([cx + wheel["outer"] * sin, cy - wheel["outer"] * cos], axis=1)
    inner = np.stack([cx + wheel["inner"] * sin, cy - wheel["inner"] * cos], axis=1)
    return np.concatenate([outer, inner[::-1]]).astype(np.int32)


def is_pinching(landmarks) -> bool:
    """Thumb tip near index tip, relative to hand size so distance from the
    camera does not change the threshold."""
    thumb, index = landmarks[THUMB_TIP], landmarks[INDEX_TIP]
    wrist, knuckle = landmarks[WRIST], landmarks[MIDDLE_MCP]
    hand_size = np.hypot(wrist.x - knuckle.x, wrist.y - knuckle.y)
    if hand_size <= 1e-6:
        return False
    return np.hypot(thumb.x - index.x, thumb.y - index.y) / hand_size < PINCH_RATIO


def draw_text(frame: np.ndarray, text: str, center: Point, scale: float, color) -> None:
    """Centred text with a dark outline, so it stays legible over any video."""
    (text_w, text_h), _ = cv2.getTextSize(text, FONT, scale, 2)
    origin = (center[0] - text_w // 2, center[1] + text_h // 2)
    cv2.putText(frame, text, origin, FONT, scale, COLOR_BLACK, 4)
    cv2.putText(frame, text, origin, FONT, scale, color, 2)


def draw_wheel(
    frame: np.ndarray,
    wheel: dict,
    palette: list[dict],
    hover_index: int | None,
    active_index: int | None,
    fingertip: Point | None,
) -> None:
    colors = [
        COLOR_ACTIVE if i == active_index else COLOR_HOVER if i == hover_index else COLOR_IDLE
        for i in range(len(palette))
    ]
    polygons = [wedge_polygon(wheel, i) for i in range(len(palette))]

    # Every wedge goes onto one overlay blended once, so the video stays visible
    # underneath and the cost does not scale with the number of chords.
    overlay = frame.copy()
    for polygon, color in zip(polygons, colors, strict=True):
        cv2.fillPoly(overlay, [polygon], color)
    cv2.addWeighted(overlay, 0.40, frame, 0.60, 0, frame)

    if fingertip is not None:
        cv2.line(frame, wheel["center"], fingertip, COLOR_WHITE, 1)

    for index, (polygon, color) in enumerate(zip(polygons, colors, strict=True)):
        cv2.polylines(frame, [polygon], True, color, 3 if index == active_index else 1, cv2.LINE_AA)
        # Idle fills stay dim, but their labels still have to be readable.
        text_color = COLOR_LABEL if color is COLOR_IDLE else color
        label_at = wedge_point(wheel, index, wheel["mid"])
        step_at = wedge_point(wheel, index, wheel["inner"] + 22)
        draw_text(frame, palette[index]["name"], label_at, 0.6, text_color)
        draw_text(frame, str(palette[index]["step"]), step_at, 0.45, text_color)

    cv2.circle(frame, wheel["center"], wheel["inner"] - 6, (70, 70, 70), 1)
    if active_index is None:
        draw_text(frame, "rest", wheel["center"], 0.5, (140, 140, 140))
    else:
        draw_text(frame, palette[active_index]["name"], wheel["center"], 0.75, COLOR_ACTIVE)


def draw_hand(frame: np.ndarray, landmarks, width: int, height: int) -> None:
    """Landmarks are normalised 0-1, so they need scaling to pixels."""
    points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]
    for connection in HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(frame, points[connection.start], points[connection.end], COLOR_HAND, 2)
    for point in points:
        cv2.circle(frame, point, 3, COLOR_HAND, -1)


def draw_fingertip(frame: np.ndarray, fingertip: Point, pinching: bool) -> None:
    cv2.circle(frame, fingertip, 11 if pinching else 8, COLOR_ACTIVE, -1)
    cv2.circle(frame, fingertip, 13, COLOR_WHITE, 1)


def menu_rows(width: int, height: int, count: int) -> list[tuple[int, int, int, int]]:
    """Row rectangles, shared by the hit test and the drawing so they cannot drift.

    Rows shrink to fit rather than running off the bottom of the frame, since
    the number of chord sets is however many are in SONGS.
    """
    available = height - MENU_TOP - MENU_BOTTOM_MARGIN
    row_height = (available - (count - 1) * MENU_ROW_GAP) // count
    row_height = max(MENU_MIN_ROW_HEIGHT, min(MENU_ROW_HEIGHT, row_height))

    pitch = row_height + MENU_ROW_GAP
    used = count * row_height + (count - 1) * MENU_ROW_GAP
    top = MENU_TOP + max(0, (available - used) // 2)
    left, right = int(width * 0.08), int(width * 0.92)
    return [(left, top + i * pitch, right, top + i * pitch + row_height) for i in range(count)]


def menu_row_at(rows: list[tuple[int, int, int, int]], point: Point | None) -> int | None:
    if point is None:
        return None
    x, y = point
    for index, (left, top, right, bottom) in enumerate(rows):
        if left <= x <= right and top <= y <= bottom:
            return index
    return None


def draw_menu(
    frame: np.ndarray,
    song_keys: list[str],
    current_song: str,
    hover_row: int | None,
    progress: float,
) -> None:
    """Dim the video and list the chord sets as rows you can point at.

    `progress` fills the hovered row as the dwell timer runs, so the selection
    reads as deliberate rather than as something that fired on its own.
    """
    height, width = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, height), COLOR_BLACK, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    middle = width // 2
    draw_text(frame, "CHORD SETS", (middle, 54), 0.8, COLOR_WHITE)
    draw_text(frame, "hold your finger on a row to pick it", (middle, 82), 0.42, COLOR_LABEL)

    for index, (key, (left, top, right, bottom)) in enumerate(
        zip(song_keys, menu_rows(width, height, len(song_keys)), strict=True)
    ):
        song = SONGS[key]
        hovered = index == hover_row
        playing_now = key == current_song
        color = COLOR_HOVER if hovered else COLOR_ACTIVE if playing_now else COLOR_LABEL

        if hovered and progress > 0.0:
            fill_right = left + int((right - left) * min(progress, 1.0))
            fill = frame.copy()
            cv2.rectangle(fill, (left, top), (fill_right, bottom), COLOR_HOVER, -1)
            cv2.addWeighted(fill, 0.35, frame, 0.65, 0, frame)

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2 if hovered else 1)
        centre_y = (top + bottom) // 2
        if bottom - top >= MENU_NOTE_MIN_HEIGHT:
            draw_text(frame, song["title"], (middle, centre_y - 8), 0.6, color)
            draw_text(frame, song["note"], (middle, centre_y + 16), 0.34, (160, 160, 160))
        else:
            draw_text(frame, song["title"], (middle, centre_y), 0.55, color)
        if playing_now:
            draw_text(frame, "*", (left + 18, centre_y), 0.6, COLOR_ACTIVE)

    draw_text(frame, "M or ESC to close", (middle, height - 30), 0.45, COLOR_LABEL)


def draw_hud(
    frame: np.ndarray, title: str, mode: str, timbre: str, fps: float, chord_name: str | None
) -> None:
    status = f"{mode.upper()}  |  {timbre}  |  {fps:4.1f} fps  |  {chord_name or '--'}"
    for text, position, scale in (
        (title, (12, 28), 0.6),
        (status, (12, frame.shape[0] - 14), 0.5),
    ):
        cv2.putText(frame, text, position, FONT, scale, COLOR_BLACK, 4)
        cv2.putText(frame, text, position, FONT, scale, COLOR_WHITE, 2)


def check_model(path: Path) -> None:
    """Exit with download instructions if the hand tracking model is missing.

    MediaPipe only reports a bare FileNotFoundError, and only after the camera
    is already on.
    """
    if not path.is_file():
        raise SystemExit(
            "The hand tracking model is missing. Download it (MediaPipe weights, "
            "8 MB, not tracked in git) with:\n\n"
            f"    curl -o {shlex.quote(str(path))} {MODEL_URL}"
        )


def open_capture(camera_index: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(camera_index)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)
    if not capture.isOpened():
        raise SystemExit(
            f"Could not open camera {camera_index}. Run "
            "'python main.py --list-cameras' to see what is available. On macOS, "
            "grant camera access in System Settings > Privacy & Security > Camera."
        )
    return capture


def list_cameras(max_index: int = 4) -> None:
    """Show one frame from every camera index so you can tell them apart.

    OpenCV cannot report device names on macOS, so looking at the picture is
    the only reliable identification. Any key steps forward, Q or ESC stops.
    """
    for index in range(max_index):
        capture = cv2.VideoCapture(index)
        ok, frame = capture.read() if capture.isOpened() else (False, None)
        capture.release()
        if not ok:
            print(f"camera {index}: unavailable")
            continue

        height, width = frame.shape[:2]
        print(f"camera {index}: {width}x{height}   ->  python main.py --camera {index}")

        preview = cv2.resize(frame, (640, int(640 * height / width)))
        caption = f"camera index {index}  ({width}x{height})"
        cv2.putText(preview, caption, (14, 34), FONT, 0.7, COLOR_BLACK, 4)
        cv2.putText(preview, caption, (14, 34), FONT, 0.7, COLOR_WHITE, 2)
        cv2.imshow("which camera is this?", preview)
        if (cv2.waitKey(0) & 0xFF) in (27, ord("q")):
            break

    cv2.destroyAllWindows()


def run(
    camera_index: int = CAMERA_INDEX,
    song: str = DEFAULT_SONG,
    timbre: str = DEFAULT_TIMBRE,
) -> None:
    check_model(MODEL_PATH)
    palette = build_palette(song)
    title = SONGS[song]["title"]
    print(f"{title} -- {SONGS[song]['note']}")

    options = HandLandmarkerOptions(
        # A str, not a Path: MediaPipe calls .encode() on it.
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    capture = open_capture(camera_index)
    print(f"using camera index {camera_index}")

    song_keys = sorted(SONGS)
    timbre_keys = list(TIMBRES)
    mode = "hover"
    show_skeleton = True
    menu_open = False
    menu_pending: int | None = None
    menu_frames = 0
    pending_wedge: int | None = None
    pending_frames = 0
    selected_wedge: int | None = None
    last_timestamp_ms = -1
    fps = 0.0
    previous_time = time.perf_counter()

    with HandLandmarker.create_from_options(options) as landmarker, Synth(timbre=timbre) as synth:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            # Cropping must happen before detection: landmarks come back
            # normalised against whatever image the detector was given.
            frame = center_square(frame)
            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # detect_for_video rejects any timestamp that does not advance.
            last_timestamp_ms = max(int(time.perf_counter() * 1000), last_timestamp_ms + 1)
            result = landmarker.detect_for_video(mp_image, last_timestamp_ms)

            fingertip: Point | None = None
            pinching = False
            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                if show_skeleton:
                    draw_hand(frame, landmarks, width, height)
                tip = landmarks[INDEX_TIP]
                fingertip = (int(tip.x * width), int(tip.y * height))
                pinching = is_pinching(landmarks)

            wheel = build_wheel(width, height, len(palette))
            hover_index = wedge_at(wheel, fingertip)

            # The fingertip jitters by a pixel or two, so a bare hover test
            # retriggers constantly along wedge borders.
            if hover_index == pending_wedge:
                pending_frames += 1
            else:
                pending_wedge, pending_frames = hover_index, 1
            if pending_frames >= DWELL_FRAMES:
                selected_wedge = pending_wedge

            playing = not menu_open and selected_wedge is not None and (mode == "hover" or pinching)
            if playing:
                chord = palette[selected_wedge]
                synth.set_chord(chord["name"], chord["freqs"])
            else:
                synth.all_off()

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - previous_time, 1e-6)
            previous_time = now

            draw_wheel(
                frame, wheel, palette, hover_index, selected_wedge if playing else None, fingertip
            )
            if fingertip is not None:
                draw_fingertip(frame, fingertip, pinching)
            draw_hud(frame, title, mode, synth.timbre, fps, synth.current)

            chosen_song: str | None = None
            if menu_open:
                rows = menu_rows(width, height, len(song_keys))
                menu_hover = menu_row_at(rows, fingertip)
                if menu_hover is not None and menu_hover == menu_pending:
                    menu_frames += 1
                else:
                    menu_pending, menu_frames = menu_hover, 0

                draw_menu(frame, song_keys, song, menu_hover, menu_frames / MENU_DWELL_FRAMES)
                # Redrawn on top: the menu dims everything under it, and an
                # invisible cursor makes the rows impossible to aim at.
                if fingertip is not None:
                    draw_fingertip(frame, fingertip, pinching)

                if menu_pending is not None and menu_frames >= MENU_DWELL_FRAMES:
                    chosen_song = song_keys[menu_pending]

            cv2.imshow("hand-tracker", frame)
            key = cv2.waitKey(1) & 0xFF

            if menu_open:
                # ESC closes the menu rather than quitting, so a mis-key while
                # browsing chord sets cannot drop you out of the app.
                if key in (27, ord("m")):
                    menu_open = False
                elif ord("1") <= key <= ord("9") and key - ord("1") < len(song_keys):
                    chosen_song = song_keys[key - ord("1")]
            elif key in (27, ord("q")):
                break
            elif key == ord("m"):
                menu_open, menu_pending, menu_frames = True, None, 0
            elif key == ord("s"):
                nxt = (timbre_keys.index(synth.timbre) + 1) % len(timbre_keys)
                synth.set_timbre(timbre_keys[nxt])
            elif key == ord("p"):
                mode = "pinch" if mode == "hover" else "hover"
            elif key == ord("h"):
                show_skeleton = not show_skeleton

            if chosen_song is not None:
                song = chosen_song
                palette = build_palette(song)
                title = SONGS[song]["title"]
                # Chord sets differ in length, so a wedge held from the old set
                # may not exist in the new one.
                pending_wedge = selected_wedge = None
                pending_frames = 0
                menu_open, menu_pending, menu_frames = False, None, 0
                synth.all_off()

        synth.all_off()
        time.sleep(RELEASE_TAIL)

    capture.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=CAMERA_INDEX,
        help="camera index to open (default: %(default)s)",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="preview each camera index so you can find the built-in one",
    )
    parser.add_argument(
        "--sound",
        choices=list(TIMBRES),
        default=DEFAULT_TIMBRE,
        help="which instrument to start on (default: %(default)s)",
    )
    parser.add_argument(
        "--song",
        choices=sorted(SONGS),
        default=DEFAULT_SONG,
        help="which progression to load (default: %(default)s)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.list_cameras:
        list_cameras()
    else:
        run(args.camera, args.song, args.sound)
