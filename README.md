import math
import numpy as np
from PIL import Image

TAU = 2.0 * math.pi
TULIP_HEIGHT = 1.15
TULIP_WIDTH = 0.42

PETAL_DEEP = np.array([150, 35, 65], dtype=float)
PETAL_PINK = np.array([235, 110, 145], dtype=float)
PETAL_PALE = np.array([250, 185, 200], dtype=float)
PETAL_BASE = np.array([210, 80, 110], dtype=float)
PISTIL_COLOR = np.array([235, 190, 55], dtype=float)
STEM_GREEN = np.array([45, 125, 65], dtype=float)
BG_COLOR = np.array([18, 16, 24], dtype=float)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mixcolor(c1, c2, t):
    t = np.clip(t, 0.0, 1.0)[..., None]
    return c1 * (1.0 - t) + c2 * t


def surface_grid(s_steps=34, u_steps=34):
    """دروستکردنی تۆڕی ڕووی پەڕە (S, U) بە شێوەی 2D."""
    s = np.linspace(0.0, 1.0, s_steps)
    u = np.linspace(-1.0, 1.0, u_steps)
    return np.meshgrid(s, u, indexing="ij")


def deep_mix(p):
    return 0.14 * smoothstep(0.1, 1.0, p)


def draw_diamond_cell(canvas, y0, y1, x0, x1, rgb, rng):
    """نەخشاندنی خانەیەک بە شێوازی دایمۆند ئارت (ناوەڕاستی درەوشاوە + لێواری کەمێک تۆختر)."""
    h = y1 - y0
    w = x1 - x0
    if h <= 0 or w <= 0:
        return

    yy, xx = np.mgrid[0:h, 0:w]
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    dist = (np.abs(yy - cy) / (cy + 1e-6)) + (np.abs(xx - cx) / (cx + 1e-6))
    facet = np.clip(1.14 - 0.35 * dist, 0.65, 1.18)
    jitter = rng.uniform(0.93, 1.07)

    cell = np.clip(rgb[None, None, :] * facet[..., None] * jitter, 0, 255).astype(np.uint8)
    canvas[y0:y1, x0:x1] = cell


def render_merged_bouquet(
    width=400,
    height=640,
    cell_size=10,
    frames=32,
    out_gif="diamond_tulip_bouquet.gif",
):
    rng = np.random.default_rng(42)
    S, U = surface_grid(s_steps=38, u_steps=36)

    # کێشانی چەند قۆناغێکی کردنەوەی پەڕەکان بە شێوەی interpolatable
    knots = np.array([0.0, 0.14, 0.42, 0.75, 1.0])
    closed = np.array([0.04, 0.25, 0.35, 0.27, 0.08])
    opened = closed + np.array([0.0, 0.22, 0.43, 0.41, 0.35])

    grid_h = height // cell_size
    grid_w = width // cell_size
    imgs = []

    for f in range(frames):
        progress = (f + 1) / frames
        open_t = smoothstep(0.15, 0.95, progress)
        bloom_profile = np.interp(S, knots, (1.0 - open_t) * closed + open_t * opened)

        canvas = np.broadcast_to(BG_COLOR.astype(np.uint8), (height, width, 3)).copy()

        # 1) قەدە سەوزەکانی چەپکە گوڵەکە (بە شێوەی پیکسڵ/دایمۆند)
        for j in range(6):
            angle = TAU * j / 6.0 + 0.10 * math.sin(progress * TAU)
            top_x = width * 0.5 + math.cos(angle) * (width * 0.16 * progress)
            top_y = height * 0.40 + math.sin(angle) * (height * 0.06 * progress)
            bot_x = width * 0.5 + (j - 2.5) * 8
            bot_y = height * 0.90

            steps = 28
            for k in range(int(steps * min(1.0, progress * 1.25))):
                t = k / steps
                sx = (1 - t) * bot_x + t * top_x + math.sin(t * math.pi + j) * 14
                sy = (1 - t) * bot_y + t * top_y
                gx = int(np.clip(sx // cell_size, 0, grid_w - 1))
                gy = int(np.clip(sy // cell_size, 0, grid_h - 1))
                draw_diamond_cell(
                    canvas,
                    gy * cell_size,
                    min(height, (gy + 1) * cell_size),
                    gx * cell_size,
                    min(width, (gx + 1) * cell_size),
                    STEM_GREEN * (0.75 + 0.35 * t),
                    rng,
                )

        # 2) گوڵە لالەکان (تێکەڵەی outline + wave + border + veins + diamond grid)
        for j in range(6):
            angle = TAU * j / 6.0 + 0.10 * math.sin(progress * TAU)
            cx = width * 0.5 + math.cos(angle) * (width * 0.16 * progress)
            cy = height * 0.40 + math.sin(angle) * (height * 0.06 * progress)

            outer = (j % 2 == 0)
            flare = (1.08 if outer else 0.90) + 0.06 * math.sin(angle)

            # شێوازی لێوار و شەپۆلی پەڕەکە
            outline = (np.sin(math.pi * S) ** 0.75) * (0.35 + 0.65 * S) ** 0.55
            wave = 0.045 * np.sin(S * 8.0 + j + progress * 2.0)
            border = 0.76 + 0.08 * np.sin(17.0 * (U + wave)) + 0.05 * np.sin(31.0 * S + 2.0 * wave)

            flame = smoothstep(0.18, 0.25, np.abs(U))
            heart = np.exp(-((U / (0.48 - 0.22 * S)) ** 2)) * smoothstep(0.08, 0.45, S)

            col = mixcolor(PETAL_DEEP, PETAL_PINK, flame * (0.55 + 0.45 * smoothstep(1.0, 0.55, S)))
            col = mixcolor(col, PETAL_DEEP, np.clip(0.65 * heart + deep_mix(progress), 0.0, 1.0))

            vein = 0.5 + 0.5 * np.cos(U * 14.0 * (1.0 - 0.2 * S) + 0.5 * np.sin(S * 6.0 + wave)) ** 3
            col = mixcolor(col, PETAL_DEEP, 0.28 * vein * flame)
            col = mixcolor(col, PETAL_PALE, 0.36 * np.exp(-((U / 0.08) ** 2)) * smoothstep(0.50, 0.85, S))
            col = mixcolor(col, PETAL_BASE, 0.80 * smoothstep(0.24, 0.02, S))

            # زیادکردنی کەمێک درەوشانەوەی ناوەڕاست (پۆڵن/تۆو) لە کاتی کرانەوەدا
            pistil_mask = (S > 0.72) & (np.abs(U) < 0.16) & (open_t > 0.45)
            col = mixcolor(col, PISTIL_COLOR, pistil_mask.astype(float) * 0.85)

            # دیاریکردنی سنووری پەڕەکە و گواستنەوەی بۆ تۆڕی دایمۆند
            petal_width = (0.36 + 0.35 * bloom_profile) * flare * border * outline
            mask = (np.abs(U) <= petal_width) & (S <= min(1.0, progress * 1.25))

            px_x = cx + U * TULIP_WIDTH * 260.0 * flare * (0.45 + 0.65 * bloom_profile)
            px_y = cy - (S * TULIP_HEIGHT * 145.0)

            gx = np.clip((px_x // cell_size).astype(int), 0, grid_w - 1)
            gy = np.clip((px_y // cell_size).astype(int), 0, grid_h - 1)

            for y_idx, x_idx, rgb in zip(gy[mask].ravel(), gx[mask].ravel(), col[mask].reshape(-1, 3)):
                draw_diamond_cell(
                    canvas,
                    y_idx * cell_size,
                    min(height, (y_idx + 1) * cell_size),
                    x_idx * cell_size,
                    min(width, (x_idx + 1) * cell_size),
                    rgb,
                    rng,
                )

        imgs.append(Image.fromarray(canvas))

    imgs[0].save(out_gif, save_all=True, append_images=imgs[1:], duration=95, loop=0)
    print(f"Saved {out_gif}")


if __name__ == "__main__":
    render_merged_bouquet()
