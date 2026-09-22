"""Build the Windows icon and preview from the CAVLAB mark."""

from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SCALE = 4
SIZE = 256 * SCALE


def box(*values):
    return tuple(int(value * SCALE) for value in values)


def main():
    image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(box(5, 5, 251, 251), radius=57 * SCALE,
                           fill="#1d0c12", outline="#743044", width=5 * SCALE)

    for radius, color, width in ((94, "#6b293b", 3), (73, "#55202e", 2)):
        draw.ellipse(box(128 - radius, 128 - radius, 128 + radius, 128 + radius),
                     outline=color, width=width * SCALE)
    draw.line((128 * SCALE, 20 * SCALE, 128 * SCALE, 48 * SCALE), fill="#ff4968", width=5 * SCALE)
    draw.line((128 * SCALE, 208 * SCALE, 128 * SCALE, 236 * SCALE), fill="#ff4968", width=5 * SCALE)
    draw.line((20 * SCALE, 128 * SCALE, 48 * SCALE, 128 * SCALE), fill="#ff4968", width=5 * SCALE)
    draw.line((208 * SCALE, 128 * SCALE, 236 * SCALE, 128 * SCALE), fill="#ff4968", width=5 * SCALE)
    for start, end in ((208, 250), (290, 332), (28, 70), (110, 152)):
        draw.arc(box(30, 30, 226, 226), start, end, fill="#b83b55", width=4 * SCALE)

    body = [(128, 54), (143, 57), (153, 65), (160, 84), (171, 137),
            (174, 170), (167, 194), (153, 210), (128, 219), (103, 210),
            (89, 194), (82, 170), (85, 137), (96, 84), (103, 65), (113, 57)]
    draw.polygon([(x * SCALE, y * SCALE) for x, y in body], fill="#e7cbd1", outline="#fff0f2")
    draw.line([(x * SCALE, y * SCALE) for x, y in body + [body[0]]], fill="#fff0f2", width=3 * SCALE, joint="curve")
    draw.rounded_rectangle(box(96, 67, 160, 113), radius=18 * SCALE,
                           fill="#572634", outline="#aa5367", width=2 * SCALE)
    draw.rounded_rectangle(box(92, 119, 164, 158), radius=8 * SCALE, fill="#7a3042")
    draw.rounded_rectangle(box(93, 165, 163, 199), radius=15 * SCALE,
                           fill="#50212d", outline="#a94a60", width=2 * SCALE)
    for rect in ((79, 77, 91, 103), (165, 77, 177, 103),
                 (77, 168, 90, 194), (166, 168, 179, 194)):
        draw.rounded_rectangle(box(*rect), radius=4 * SCALE, fill="#1a0c11", outline="#aa5367", width=2 * SCALE)
    draw.line((103 * SCALE, 59 * SCALE, 116 * SCALE, 59 * SCALE), fill="#ff4968", width=5 * SCALE)
    draw.line((140 * SCALE, 59 * SCALE, 153 * SCALE, 59 * SCALE), fill="#ff4968", width=5 * SCALE)
    draw.line((112 * SCALE, 181 * SCALE, 144 * SCALE, 181 * SCALE), fill="#ff4968", width=4 * SCALE)
    draw.ellipse(box(124, 124, 132, 132), fill="#ff4968")

    image = image.resize((512, 512), Image.Resampling.LANCZOS)
    assets = ROOT / "assets"
    image.save(assets / "cavlab.png")
    image.save(assets / "cavlab.ico", format="ICO",
               sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    print("Created {} and {}".format(assets / "cavlab.png", assets / "cavlab.ico"))


if __name__ == "__main__":
    main()
