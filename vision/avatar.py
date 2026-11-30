# avatar.py - profile picture without a photo: coloured circle + first letter of the name.
# Same name -> always the same colour. Unknown visitors (no name) -> grey "?".
# avatar_svg() for the web page / Pepper tablet, avatar_img() for OpenCV windows. Nothing is stored.
import hashlib



COLOURS = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e", "#17becf", "#e377c2", "#8c564b"]
GREY = "#9e9e9e"


def colour(name):
    if not name:
        return GREY
    return COLOURS[int(hashlib.md5(name.strip().lower().encode()).hexdigest(), 16) % len(COLOURS)]


def letter(name):
    return name.strip()[0].upper() if name and name.strip() else "?"


def avatar_svg(name, size=96):
    """SVG string (put it straight into the HTML)."""
    r = size // 2
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
            f'<circle cx="{r}" cy="{r}" r="{r}" fill="{colour(name)}"/>'
            f'<text x="50%" y="50%" dy=".35em" text-anchor="middle" font-family="sans-serif" '
            f'font-size="{int(size * 0.5)}" fill="#ffffff">{letter(name)}</text></svg>')


def avatar_img(name, size=96):
    """BGR image for OpenCV (paste into the camera window)."""
    import cv2, numpy as np                                 # only here: chat_demo can use avatar_svg() without OpenCV
    img = np.full((size, size, 3), 255, np.uint8)
    h = colour(name).lstrip("#")
    bgr = (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))
    cv2.circle(img, (size // 2, size // 2), size // 2 - 1, bgr, -1, cv2.LINE_AA)
    t = letter(name)
    scale = size / 48
    (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
    cv2.putText(img, t, ((size - tw) // 2, (size + th) // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 3,
                cv2.LINE_AA)
    return img