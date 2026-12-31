"""Native MAGI-2 rates and end trimming for four-frame video latent groups."""
import math

TRIMMED_RATES = (16., 20.)
RATES = (12.5, *TRIMMED_RATES, 25.)
RATE_ERROR = "Choose 12.5, 16, 20 or 25 fps (16 and 20 are experimental)."

def target(seconds, fps=20.):
    """Round to the nearest frame, rounding a half frame up. Keep the legacy 20 fps default."""
    if fps not in TRIMMED_RATES:
        raise ValueError("Only 16 and 20 fps use an explicit frame count")
    if not math.isfinite(seconds) or not 0 < seconds <= 30:
        raise ValueError("Invalid MAGI-2 duration")
    return max(1, math.floor(fps * seconds + .5000001))

def timing(fps, stats, seconds):
    # Keep the original four fields for both original frame rates.
    if fps not in RATES:
        raise ValueError(RATE_ERROR)
    if fps in TRIMMED_RATES:
        return float(fps), stats, target(seconds, fps)
    return float(fps), stats

def visible(fps, frames, extra):
    if fps not in RATES or frames < 1:
        raise ValueError("Invalid MAGI-2 video clock")
    if fps in TRIMMED_RATES:
        if (len(extra) != 1 or type(extra[0]) is not int
                or not max(1, frames - 4) <= extra[0] <= frames):
            raise ValueError(f"{fps:g} fps requires the original target frame count")
        return extra[0]
    if extra:
        raise ValueError("Unexpected extra MAGI-2 timing information")
    return frames
