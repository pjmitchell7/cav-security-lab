"""Build the Windows icon and preview from the CAVLAB guidance mark."""

from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SCALE = 4
SIZE = 256 * SCALE


def xy(*values):
    return tuple(int(value * SCALE) for value in values)


def main():
    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    draw.rounded_rectangle(xy(5, 5, 251, 251), radius=55 * SCALE,
                           fill="#190b10", outline="#713044", width=5 * SCALE)

    # A single car at the fork makes the mark read as remote guidance, not radar.
    route = [(128, 160), (128, 144), (91, 116), (91, 74)]
    draw.line([xy(*point) for point in route], fill="#ff4968",
              width=10 * SCALE, joint="curve")
    route = [(128, 144), (165, 116), (165, 74)]
    draw.line([xy(*point) for point in route], fill="#df7890",
              width=8 * SCALE, joint="curve")
    for center, radius, fill, outline in (
        ((91, 71), 12, "#ff4968", "#ffe7ed"),
        ((165, 71), 10, "#df7890", "#ffe7ed"),
        ((128, 144), 7, "#f5cb80", "#190b10"),
    ):
        draw.ellipse(xy(center[0] - radius, center[1] - radius,
                        center[0] + radius, center[1] + radius),
                     fill=fill, outline=outline, width=2 * SCALE)

    body = [(109, 158), (147, 158), (155, 171), (160, 204),
            (151, 220), (105, 220), (96, 204), (101, 171)]
    draw.polygon([xy(*point) for point in body], fill="#f3e1e6")
    draw.line([xy(*point) for point in body + [body[0]]], fill="#fff8fa",
              width=3 * SCALE, joint="curve")
    draw.rounded_rectangle(xy(108, 165, 148, 183), radius=7 * SCALE,
                           fill="#622b3b", outline="#a95168", width=2 * SCALE)
    draw.rounded_rectangle(xy(104, 189, 152, 207), radius=5 * SCALE,
                           fill="#7d3448")
    draw.line((109 * SCALE, 162 * SCALE, 119 * SCALE, 162 * SCALE),
              fill="#ff4968", width=4 * SCALE)
    draw.line((137 * SCALE, 162 * SCALE, 147 * SCALE, 162 * SCALE),
              fill="#ff4968", width=4 * SCALE)
    for rect in ((91, 174, 101, 193), (155, 174, 165, 193),
                 (92, 203, 102, 216), (154, 203, 164, 216)):
        draw.rounded_rectangle(xy(*rect), radius=3 * SCALE,
                               fill="#13090d", outline="#b45b70", width=2 * SCALE)

    image = image.resize((512, 512), Image.Resampling.LANCZOS)
    assets = ROOT / "assets"
    image.save(assets / "cavlab.png")
    icon_sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
    image.save(assets / "cavlab.ico", format="ICO", sizes=icon_sizes)
    image.save(assets / "cavlab-guidance.ico", format="ICO", sizes=icon_sizes)
    print("Created {} and {}".format(assets / "cavlab.png", assets / "cavlab-guidance.ico"))


if __name__ == "__main__":
    main()
