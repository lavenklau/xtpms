"""Stitch rendered panels into a comparison sheet.

usage:
  python compose_sheet.py sheet.png --cols 200=20% 350=35% 500=50% \
      --row "MCF+V=iwpmcf_{}/render.png" --row "PF+V=pf_iwp_{}/render.png"

Each --row is LABEL=PATTERN where {} is replaced by the column tag.
Rendered at the same size assumed (default 380 px); resized with Lanczos if not.
"""
import sys
from PIL import Image, ImageDraw


def main():
    out = sys.argv[1]
    cols, rows = [], []
    args = sys.argv[2:]
    i = 0
    while i < len(args):
        if args[i] == "--cols":
            i += 1
            while i < len(args) and not args[i].startswith("--"):
                tag, lab = args[i].split("=", 1)
                cols.append((tag, lab))
                i += 1
        elif args[i] == "--row":
            rows.append(tuple(args[i + 1].split("=", 1)))
            i += 2
        else:
            raise SystemExit("bad arg " + args[i])
    W = 380
    HDR = 20
    sheet = Image.new("RGB", (W * len(cols), (W + HDR) * len(rows)), "white")
    d = ImageDraw.Draw(sheet)
    for r, (label, pat) in enumerate(rows):
        for c, (tag, lab) in enumerate(cols):
            im = Image.open(pat.format(tag)).convert("RGB").resize((W, W), getattr(Image, "Resampling", Image).LANCZOS)
            y = HDR + r * (W + HDR)
            sheet.paste(im, (c * W, y))
            d.text((c * W + 8, y - 16), "%s  phi=%s" % (label, lab), fill="black")
    sheet.save(out)
    print("wrote", out, sheet.size)


if __name__ == "__main__":
    main()
