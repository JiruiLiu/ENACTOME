"""Convert image/video frames to the Allen LGN contrast movie convention."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def allen_frame(image, *, height=120, width=240, resize="fit_pad"):
    """Convert to grayscale with LANCZOS resizing and luminance / 127.5 - 1 contrast; pad
    with neutral gray.
    """
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (127, 127, 127, 255))
        image = Image.alpha_composite(background, rgba)
    gray = image.convert("L")
    if resize == "stretch":
        prepared = gray.resize((width, height), Image.Resampling.LANCZOS)
    elif resize == "center_crop":
        prepared = ImageOps.fit(gray, (width, height), method=Image.Resampling.LANCZOS)
    elif resize == "fit_pad":
        scale = min(width / gray.width, height / gray.height)
        size = (max(1, min(width, round(gray.width * scale))),
                max(1, min(height, round(gray.height * scale))))
        prepared = gray.resize(size, Image.Resampling.LANCZOS)
        canvas = np.zeros((height, width), dtype=np.float32)
        row, col = (height - size[1]) // 2, (width - size[0]) // 2
        canvas[row:row + size[1], col:col + size[0]] = np.asarray(prepared, dtype=np.float32) / 127.5 - 1.
        return canvas
    else:
        raise ValueError(f"Unknown resize mode: {resize}")
    return np.asarray(prepared, dtype=np.float32) / 127.5 - 1.


def open_movie(path: Path, *, frame_rate=60., duration_sec=None, baseline_ms=500.,
               tail_ms=250., resize="fit_pad", source_fps=None):
    """Return a frame iterator and complete stimulus metadata."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if frame_rate <= 0 or baseline_ms < 0 or tail_ms < 0 or (duration_sec is not None and duration_sec <= 0):
        raise ValueError("Frame rate/duration must be positive and gray intervals nonnegative")
    reader = None
    if path.suffix.lower() in IMAGE_SUFFIXES:
        with Image.open(path) as image:
            static_frame = allen_frame(image, resize=resize)
        duration = 1. if duration_sec is None else duration_sec
        source = {"kind": "image", "source_fps": None}
    else:
        import imageio.v2 as imageio
        reader = imageio.get_reader(str(path), format="ffmpeg")
        try:
            fps = float(source_fps if source_fps is not None else reader.get_meta_data().get("fps", 0.))
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Video frame rate is unavailable; provide --source-fps")
            source_count = reader.count_frames()
            duration = source_count / fps
            if duration_sec is not None:
                duration = min(duration, duration_sec)
            source = {"kind": "video", "source_fps": fps, "source_frames": source_count}
        except BaseException:
            reader.close()
            raise
    stimulus_count = int(math.ceil(duration * frame_rate - 1e-10))
    if stimulus_count <= 0:
        if reader is not None:
            reader.close()
        raise ValueError("The input did not yield any frames")
    baseline_count = int(round(baseline_ms * frame_rate / 1000.))
    tail_count = int(round(tail_ms * frame_rate / 1000.))
    total = baseline_count + stimulus_count + tail_count
    metadata = {**source, "input": str(path), "height": 120, "width": 240,
        "frame_rate_hz": frame_rate, "resize": resize, "contrast_range": [-1, 1],
        "neutral_gray": 0., "baseline_ms": 1000. * baseline_count / frame_rate,
        "stimulus_ms": 1000. * stimulus_count / frame_rate,
        "tail_ms": 1000. * tail_count / frame_rate, "duration_ms": 1000. * total / frame_rate,
        "frames": total}

    def frames():
        try:
            gray = np.zeros((120, 240), dtype=np.float32)
            for _ in range(baseline_count):
                yield gray
            if reader is None:
                for _ in range(stimulus_count):
                    yield static_frame
            else:
                source_index = -1
                last_wanted = -1
                current = None
                for index in range(stimulus_count):
                    wanted = min(source_count - 1, int(math.floor(index * fps / frame_rate + 1e-10)))
                    while source_index < wanted:
                        raw = reader.get_next_data()
                        source_index += 1
                    if current is None or wanted != last_wanted:
                        current = allen_frame(Image.fromarray(raw), resize=resize)
                    last_wanted = wanted
                    yield current
            for _ in range(tail_count):
                yield gray
        finally:
            if reader is not None:
                reader.close()
    return frames(), metadata
