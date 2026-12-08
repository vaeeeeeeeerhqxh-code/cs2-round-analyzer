"""Наложение пиксельных координат на исходный радар Mirage."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


COLORS = {"CT": (85, 191, 255), "T": (255, 164, 65)}
RADAR_SIZE = 1024


def density_grid(players, side, bins=48):
    alive = players.loc[players["side"].eq(side) & players["hp"].gt(0)]
    # Строки изображения — Y сверху вниз, столбцы — X слева направо.
    grid, _, _ = np.histogram2d(alive["y"], alive["x"], bins=bins,
                                range=((0, RADAR_SIZE), (0, RADAR_SIZE)))
    return grid


def density_image(radar, grid, side, maximum):
    layer = np.zeros((*grid.shape, 4), dtype=np.uint8)
    layer[:, :, :3] = COLORS[side]
    if maximum:
        layer[:, :, 3] = np.rint(240 * np.log1p(grid) / np.log1p(maximum)).astype("uint8")
    overlay = Image.fromarray(layer).resize(radar.size, Image.Resampling.NEAREST)
    return Image.alpha_composite(radar.convert("RGBA"), overlay)


def frame_image(radar, players):
    image = radar.convert("RGB").resize((RADAR_SIZE, RADAR_SIZE))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=20)
    for number, row in enumerate(players.itertuples(), start=1):
        x, y = row.x, row.y
        box = (x - 13, y - 13, x + 13, y + 13)
        color = COLORS[row.side]
        if row.hp > 0:
            draw.ellipse(box, fill=color, outline="white", width=2)
        else:
            draw.rectangle(box, fill="#19212c", outline=color, width=3)
        draw.text((x, y), str(number), anchor="mm", font=font,
                  fill="black" if row.hp > 0 else "white")
    return image
