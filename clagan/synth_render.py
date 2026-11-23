"""SymFlowers-T2I: a controlled, captioned flower dataset with exact attribute ground truth.

Half the images are TOP views (radially symmetric bloom, uniformly random in-plane angle,
isotropic background -> the image distribution is rotation invariant, rotation is NOT identifiable).
Half are SIDE views (stem from the ground, sky above -> rotation is trivially identifiable).
"""
import numpy as np
import cv2

S = 256  # render size, downsampled to 64 with area interpolation
COLORS = {"red": (200, 30, 35), "pink": (240, 130, 175), "yellow": (245, 215, 40), "white": (240, 240, 235),
          "purple": (130, 60, 170), "orange": (245, 140, 30), "blue": (60, 100, 220)}
CENTERS = {"yellow": (240, 200, 30), "black": (35, 25, 20), "white": (235, 235, 225), "green": (90, 150, 50)}
NPET = {5: "five", 6: "six", 8: "eight"}
TOPBG = {"leafy green": (55, 110, 45), "brown soil": (110, 80, 55), "dark": (30, 30, 35)}
SKIES = {"blue": ((150, 195, 240), (215, 235, 250)), "sunset": ((240, 150, 90), (250, 215, 160))}


def jitter(c, rng, a=18):
    return tuple(int(np.clip(v + rng.integers(-a, a + 1), 0, 255)) for v in c)


def iso_background(rng, base):
    img = np.empty((S, S, 3), np.float32)
    img[:] = jitter(base, rng, 10)
    for _ in range(140):  # isotropic blobs
        c = jitter(base, rng, 28)
        cv2.circle(img, (int(rng.integers(0, S)), int(rng.integers(0, S))), int(rng.integers(6, 26)), c, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(img, (0, 0), 3)


def petal_poly(cx, cy, ang, r0, r1, width, pointed):
    t = np.linspace(0, 1, 24)
    w = width * np.sin(np.pi * t) ** (0.6 if not pointed else 1.3)
    if pointed:
        w = w * (1 - 0.35 * t)
    rr = r0 + (r1 - r0) * t
    left = np.stack([rr, w], 1)
    right = np.stack([rr[::-1], -w[::-1]], 1)
    pts = np.concatenate([left, right])
    ca, sa = np.cos(ang), np.sin(ang)
    x = cx + pts[:, 0] * ca - pts[:, 1] * sa
    y = cy + pts[:, 0] * sa + pts[:, 1] * ca
    return np.stack([x, y], 1).astype(np.int32)


def render_top(rng, a):
    img = iso_background(rng, TOPBG[a["bg"]])
    R = S * (0.40 if a["size"] == "large" else 0.27) * rng.uniform(0.92, 1.08)
    off_r, off_a = rng.uniform(0, 0.06 * S), rng.uniform(0, 2 * np.pi)  # isotropic offset
    cx, cy = S / 2 + off_r * np.cos(off_a), S / 2 + off_r * np.sin(off_a)
    phi = rng.uniform(0, 2 * np.pi)
    n = a["n"]
    base = np.array(COLORS[a["color"]], np.float32)
    width = R * (0.42 if a["shape"] == "round" else 0.30) * (5 / n) ** 0.5
    for i in range(n):
        ang = phi + 2 * np.pi * i / n
        col = tuple(float(v) for v in np.clip(base + rng.normal(0, 8, 3), 0, 255))
        cv2.fillPoly(img, [petal_poly(cx, cy, ang, R * 0.12, R, width, a["shape"] == "pointed")], col, cv2.LINE_AA)
        dark = tuple(float(v) for v in base * 0.7)
        p0 = (int(cx + R * 0.2 * np.cos(ang)), int(cy + R * 0.2 * np.sin(ang)))
        p1 = (int(cx + R * 0.75 * np.cos(ang)), int(cy + R * 0.75 * np.sin(ang)))
        cv2.line(img, p0, p1, dark, 2, cv2.LINE_AA)
    cr = R * 0.26
    cc = np.array(CENTERS[a["center"]], np.float32)
    cv2.circle(img, (int(cx), int(cy)), int(cr), tuple(float(v) for v in cc), -1, cv2.LINE_AA)
    for _ in range(25):
        rr, aa = rng.uniform(0, cr * 0.85), rng.uniform(0, 2 * np.pi)
        cv2.circle(img, (int(cx + rr * np.cos(aa)), int(cy + rr * np.sin(aa))), 3,
                   tuple(float(v) for v in cc * 0.75), -1, cv2.LINE_AA)
    return img


def render_side(rng, a):
    img = np.empty((S, S, 3), np.float32)
    top, bot = SKIES[a["sky"]]
    t = np.linspace(0, 1, S)[:, None, None]
    img[:] = (np.array(top) * (1 - t) + np.array(bot) * t)
    hz = int(S * rng.uniform(0.74, 0.84))
    ground = np.array(jitter((70, 130, 50), rng, 12), np.float32)
    img[hz:] = ground
    for _ in range(60):
        x, y = int(rng.integers(0, S)), int(rng.integers(hz, S))
        cv2.line(img, (x, y), (x + int(rng.integers(-4, 5)), y - int(rng.integers(6, 16))),
                 tuple(float(v) for v in ground * 0.75), 2, cv2.LINE_AA)
    big = a["size"] == "large"
    bw = S * (0.36 if big else 0.24) * rng.uniform(0.92, 1.08)  # bloom width
    bx = S / 2 + rng.uniform(-0.08, 0.08) * S
    by = S * (0.30 if big else 0.38) + rng.uniform(-0.04, 0.04) * S
    sway = rng.uniform(-0.06, 0.06) * S
    pts = np.array([[bx + sway * (1 - s) ** 2, by + (S * 0.97 - by) * s] for s in np.linspace(0, 1, 30)], np.int32)
    cv2.polylines(img, [pts], False, (50, 120, 40), int(S * 0.025), cv2.LINE_AA)
    for li in range(a["leaves"]):
        side = 1 if (li == 0) == (rng.uniform() < 0.5) else -1
        ly = by + (S * 0.95 - by) * rng.uniform(0.45, 0.7)
        lx = bx + sway * 0.2
        cv2.ellipse(img, (int(lx + side * S * 0.08), int(ly)), (int(S * 0.10), int(S * 0.03)),
                    -side * 35, 0, 360, (60, 140, 45), -1, cv2.LINE_AA)
    base = np.array(COLORS[a["color"]], np.float32)
    dark = tuple(float(v) for v in base * 0.75)
    col = tuple(float(v) for v in base)
    # cup-shaped bloom: back petals, centre petal, rounded base
    h = bw * 1.0
    cv2.ellipse(img, (int(bx), int(by + h * 0.15)), (int(bw * 0.5), int(h * 0.42)), 0, 0, 180, dark, -1, cv2.LINE_AA)
    for dx, sc in [(-0.28, dark), (0.28, dark), (0.0, col)]:
        P = np.array([[bx + dx * bw - bw * 0.22, by + h * 0.2], [bx + dx * bw, by - h * 0.45],
                      [bx + dx * bw + bw * 0.22, by + h * 0.2]], np.int32)
        cv2.fillPoly(img, [P], sc, cv2.LINE_AA)
    cv2.ellipse(img, (int(bx), int(by + h * 0.18)), (int(bw * 0.42), int(h * 0.36)), 0, 0, 180, col, -1, cv2.LINE_AA)
    return img


def caption_top(rng, a):
    n, c, sh, ce, sz, bg = NPET[a["n"]], a["color"], a["shape"], a["center"], a["size"], a["bg"]
    shw = rng.choice(["pointed", "sharp"]) if sh == "pointed" else rng.choice(["rounded", "round"])
    T = [f"a top view of a flower with {n} {shw} {c} petals and a {ce} center",
         f"seen from above, this {sz} flower has {n} {c} petals around a {ce} middle",
         f"this flower viewed from above has {shw} {c} petals and a {ce} center on a {bg} background",
         f"a {sz} {c} flower photographed from directly above with {n} petals",
         f"looking down on a flower with {n} {shw} petals that are {c} and a {ce} center",
         f"overhead view of a {c} flower with a {ce} center, {n} petals, {bg} background"]
    return list(rng.choice(T, 5, replace=False))


def caption_side(rng, a):
    c, sz, lv, sky = a["color"], a["size"], a["leaves"], a["sky"]
    lw = {1: "one leaf", 2: "two leaves"}[lv]
    T = [f"a side view of a {sz} {c} tulip on a green stem with {lw} under a {sky} sky",
         f"a {c} cup shaped flower standing upright on a stem with {lw}",
         f"seen from the side, this {sz} flower has {c} petals and a long stem against a {sky} sky",
         f"an upright {c} tulip growing from the grass with {lw}",
         f"profile view of a {sz} {c} flower on a stem, {sky} sky in the background",
         f"a {c} flower seen from the side with {lw} on its stem"]
    return list(rng.choice(T, 5, replace=False))


def sample(rng, view):
    a = {"view": view, "color": str(rng.choice(list(COLORS))), "size": str(rng.choice(["small", "large"]))}
    if view == "top":
        a.update(n=int(rng.choice(list(NPET))), shape=str(rng.choice(["round", "pointed"])),
                 center=str(rng.choice(list(CENTERS))), bg=str(rng.choice(list(TOPBG))))
    else:
        a.update(leaves=int(rng.choice([1, 2])), sky=str(rng.choice(list(SKIES))))
    return a


def build(n, seed, out=128, log_every=0):
    rng = np.random.default_rng(seed)
    imgs = np.zeros((n, out, out, 3), np.uint8)
    attrs, caps = [], []
    for i in range(n):
        view = "top" if i % 2 == 0 else "side"
        a = sample(rng, view)
        im = render_top(rng, a) if view == "top" else render_side(rng, a)
        im = im + rng.normal(0, 3, im.shape)  # sensor noise
        imgs[i] = cv2.resize(np.clip(im, 0, 255).astype(np.uint8), (out, out), interpolation=cv2.INTER_AREA)
        if log_every and (i + 1) % log_every == 0:
            print(f"  rendered {i + 1}/{n}", flush=True)
        attrs.append(a)
        caps.append(caption_top(rng, a) if view == "top" else caption_side(rng, a))
    return imgs, attrs, caps


