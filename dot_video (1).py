"""
Reel effect: scattered dots -> picture made of tiny dots, for the whole video.

Install:  pip install opencv-python numpy imageio-ffmpeg
Run:      python dot_video.py input.mp4        (a photo also works)
Options:  --clear      fade into a clear B&W picture at the end
          --reverse    play the effect backwards
          --cell 4     more space between dots (default 3)
"""
import argparse
import subprocess
import sys

import cv2
import imageio_ffmpeg
import numpy as np

PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# Timing of the effect, in seconds
SCATTER = 0.8   # only the dot cloud
GATHER = 2.5    # dots move into place
HOLD = 2.0      # grainy picture
REVEAL = 1.0    # fade into the clear picture


def smooth(x):
    """Ease in and out, between 0 and 1."""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


class DotEffect:
    def __init__(self, width, height, cell):
        self.w, self.h = width, height
        self.pad = int(width * 0.05) // 2 * 2          # black border
        self.W, self.H = width + 2 * self.pad, height + 2 * self.pad
        self.rng = rng = np.random.default_rng(7)

        # One particle per small cell of the picture
        self.cols, self.rows = width // cell, height // cell
        gx, gy = np.meshgrid(np.arange(self.cols), np.arange(self.rows))
        n = self.n = gx.size

        # Where each particle must end up
        self.home_x = self.pad + gx.ravel() * cell + rng.uniform(0, cell - 1, n)
        self.home_y = self.pad + gy.ravel() * cell + rng.uniform(0, cell - 1, n)

        # Where it starts: a random place, giving a cloud with soft edges
        spread = self.pad / 3
        self.start_x = self.pad + rng.uniform(0, width, n) + rng.normal(0, spread, n)
        self.start_y = self.pad + rng.uniform(0, height, n) + rng.normal(0, spread, n)

        # The cloud is brightest in the middle
        dx = (self.start_x - self.W / 2) / (self.W / 2)
        dy = (self.start_y - self.H / 2) / (self.H / 2)
        self.glow = 0.85 * np.exp(-1.5 * (dx * dx + dy * dy)) + 0.08

        self.delay = rng.uniform(0, 0.4, n)            # not all arrive together
        self.threshold = rng.random(n)

    def grain(self, gray, gather):
        """Dot frame. gather: 0 = scattered cloud, 1 = picture formed."""
        rng, n = self.rng, self.n
        small = cv2.resize(gray, (self.cols, self.rows), interpolation=cv2.INTER_AREA)
        value = (small.ravel() / 255.0) ** 1.4         # deeper shadows

        e = smooth((gather - self.delay) / 0.6)
        wobble = (1 - e) * 4
        x = self.start_x + (self.home_x - self.start_x) * e + rng.normal(0, 1, n) * wobble
        y = self.start_y + (self.home_y - self.start_y) * e + rng.normal(0, 1, n) * wobble

        # Change some dots every frame: this gives the TV static shimmer
        change = rng.random(n) < 0.3
        self.threshold[change] = rng.random(change.sum())

        # Brighter area = higher chance that a dot lights up
        lit = self.threshold < self.glow * (1 - e) + value * e

        canvas = np.zeros((self.H, self.W), np.uint8)
        xi = np.clip(x[lit], 0, self.W - 2).astype(np.int32)
        yi = np.clip(y[lit], 0, self.H - 2).astype(np.int32)
        canvas[yi, xi] = 245
        return cv2.dilate(canvas, np.ones((3, 3), np.uint8))

    def clear(self, gray):
        """Flat comic-style tones with horizontal scan lines."""
        soft = cv2.bilateralFilter(gray, 7, 50, 7)
        flat = ((soft // 32) * 32 + 16).astype(np.float32)   # 8 shades
        flat[1::4] *= 0.8
        flat[2::4] *= 0.55

        canvas = np.zeros((self.H, self.W), np.uint8)
        canvas[self.pad:self.pad + self.h, self.pad:self.pad + self.w] = flat.astype(np.uint8)
        return canvas


def main():
    parser = argparse.ArgumentParser(description="Dot reel effect")
    parser.add_argument("input")
    parser.add_argument("output", nargs="?", default="dots.mp4")
    parser.add_argument("--cell", type=int, default=3)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--clear", action="store_true")
    args = parser.parse_args()

    if args.cell < 2:
        sys.exit("--cell must be 2 or more")

    photo = args.input.lower().endswith(PHOTO_TYPES)
    if photo:
        frame = cv2.imread(args.input)
        fps, total = 30, 30 * 8                        # makes an 8 second video
    else:
        video = cv2.VideoCapture(args.input)
        _, frame = video.read()
        fps = video.get(cv2.CAP_PROP_FPS) or 30
        total = video.get(cv2.CAP_PROP_FRAME_COUNT)
    if frame is None:
        sys.exit(f"Could not open: {args.input}")

    # Longest side at most 1280 px
    h, w = frame.shape[:2]
    scale = min(1.0, 1280 / max(h, w))
    w, h = int(w * scale) // 4 * 4, int(h * scale) // 4 * 4

    effect = DotEffect(w, h, args.cell)
    # Exposure levels from the first frame: keeps skin bright and eyes dark
    low, high = np.percentile(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (2, 97))
    gain = 255 / max(high - low, 1)

    duration = total / fps if total > 0 else 8
    speed = min(1.0, duration / 8)                     # short clips: play effect faster

    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "gray",
        "-s", f"{effect.W}x{effect.H}", "-r", str(fps), "-i", "-",
    ]
    if not photo:                                      # keep the original sound
        command += ["-i", args.input, "-map", "0:v:0", "-map", "1:a:0?",
                    "-c:a", "aac", "-shortest"]
    command += ["-c:v", "libx264", "-crf", "20", "-maxrate", "16M", "-bufsize", "32M",
                "-pix_fmt", "yuv420p", args.output]     # cap keeps the file small
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)

    count = 0
    while frame is not None:
        t = count / fps
        if args.reverse:
            t = max(0, duration - t)
        t /= speed

        gray = cv2.cvtColor(cv2.resize(frame, (w, h)), cv2.COLOR_BGR2GRAY)
        gray = np.clip((gray - low) * gain, 0, 255).astype(np.uint8)
        blur = cv2.GaussianBlur(gray, (0, 0), 3)       # sharpen eyes and lashes
        gray = cv2.addWeighted(gray, 1.7, blur, -0.7, 0)

        gather = (t - SCATTER) / GATHER
        reveal = float(smooth((t - SCATTER - GATHER - HOLD) / REVEAL)) if args.clear else 0

        if reveal <= 0:
            out = effect.grain(gray, gather)
        elif reveal >= 1:
            out = effect.clear(gray)
        else:
            out = cv2.addWeighted(effect.grain(gray, gather), 1 - reveal,
                                  effect.clear(gray), reveal, 0)

        ffmpeg.stdin.write(out.tobytes())
        count += 1
        if count % 30 == 0:
            print(f"\rFrames done: {count}", end="", flush=True)

        if photo:
            if count >= total:
                break
        else:
            _, frame = video.read()

    ffmpeg.stdin.close()
    if ffmpeg.wait() != 0:
        sys.exit("\nffmpeg failed, see the message above")
    print(f"\rDone: {count} frames -> {args.output}")


if __name__ == "__main__":
    main()
