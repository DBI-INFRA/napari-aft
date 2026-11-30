"""Closing card: the two cells of the opening with their order parameters, and the method's
citation."""

from common import CAPTION_SIZE
from scene_intro import add_cells

DURATION = 6.0


def build(fig):
    for score in add_cells(fig)[2]:
        score.set_alpha(1)
    text = {"ha": "center", "va": "center", "color": "white"}
    fig.text(0.5, 0.125, "AFT: Alignment by Fourier Transform", fontsize=CAPTION_SIZE + 8, **text)
    fig.text(
        0.5,
        0.055,
        "Marcotti et al. (2021), Front. Comput. Sci. 3:745831",
        fontsize=CAPTION_SIZE - 4,
        **text,
    )
    return DURATION, lambda t: None
