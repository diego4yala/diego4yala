import os
import sys
import traceback
import numpy as np
import pygame

COLS, ROWS = 150, 80
CW, CH = 7, 12
W, H = COLS * CW, ROWS * CH

DENSITY_CHARS = ".:-=+*■"
BPM = 125
BEAT = 60.0 / BPM
NUM_LINES = 88

# Tunable thickness multipliers (relative to sphere radius Rp)
INCOMING_THICKNESS = 0.55
WRAP_THICKNESS = 0.28
WAKE_THICKNESS = 0.52


def make_font(size: int, bold: bool = False):
    for name in ("consolas", "dejavusansmono", "liberationmono", "couriernew", None):
        try:
            return pygame.font.SysFont(name, size, bold=bold)
        except Exception:
            continue
    return pygame.font.Font(None, size)


pygame.init()
pygame.display.set_caption("Smooth Gradient Flow — Thicker Incoming & Post-Impact Red Line")
screen = pygame.display.set_mode((W, H))
font = make_font(12, bold=True)
hud = make_font(14, bold=False)
clock = pygame.time.Clock()

# ---------- colors & smooth gradient glyphs ----------
BG_COLOR = (8, 7, 15)

NUM_STEEL = 24
steel_glyphs = []
for i in range(NUM_STEEL):
    u_s = i / (NUM_STEEL - 1)
    ch = DENSITY_CHARS[min(len(DENSITY_CHARS) - 1, int(u_s * len(DENSITY_CHARS)))]
    r = int(16 + 234 * (u_s ** 1.12))
    g = int(18 + 235 * (u_s ** 1.10))
    b = int(28 + 227 * (u_s ** 1.04))
    steel_glyphs.append(font.render(ch, True, (min(255, r), min(255, g), min(255, b))))

FLOW_DIRS = ["\\", "|", "/", "-", "."]
GRAD_STEPS = 24
SHADE_STEPS = 8


def lerp_rgb(c1, c2, t_val):
    t_c = float(np.clip(t_val, 0.0, 1.0))
    return (
        c1[0] + (c2[0] - c1[0]) * t_c,
        c1[1] + (c2[1] - c1[1]) * t_c,
        c1[2] + (c2[2] - c1[2]) * t_c,
    )


def sample_flow_gradient(g_norm):
    stops = [
        (0.00, (192, 168, 244)),
        (0.35, (118, 76, 218)),
        (0.65, (245, 42, 68)),
        (0.82, (255, 110, 68)),
        (0.92, (255, 165, 42)),
        (1.00, (255, 224, 72)),
    ]
    g = float(np.clip(g_norm, 0.0, 1.0))
    for idx in range(len(stops) - 1):
        p0, col0 = stops[idx]
        p1, col1 = stops[idx + 1]
        if p0 <= g <= p1:
            local_t = (g - p0) / max(p1 - p0, 1e-6)
            smooth_t = local_t * local_t * (3.0 - 2.0 * local_t)
            return lerp_rgb(col0, col1, smooth_t)
    return stops[-1][1]


flow_glyphs = []
for ch in FLOW_DIRS:
    grad_list = []
    for gi in range(GRAD_STEPS):
        base_r, base_g, base_b = sample_flow_gradient(gi / (GRAD_STEPS - 1))
        shade_list = []
        for si in range(SHADE_STEPS):
            s_norm = (si + 0.5) / SHADE_STEPS
            lum = 0.28 + 0.72 * (s_norm ** 0.85)
            ch_use = "." if (ch != "." and si == 0) else ch
            col_tuple = (
                int(np.clip(BG_COLOR[0] + (base_r - BG_COLOR[0]) * lum, 0, 255)),
                int(np.clip(BG_COLOR[1] + (base_g - BG_COLOR[1]) * lum, 0, 255)),
                int(np.clip(BG_COLOR[2] + (base_b - BG_COLOR[2]) * lum, 0, 255)),
            )
            shade_list.append(font.render(ch_use, True, col_tuple))
        grad_list.append(shade_list)
    flow_glyphs.append(grad_list)

# ---------- grid & flow coordinates (top-left -> bottom-right) ----------
y, x = np.mgrid[0:ROWS, 0:COLS]
PX = (x + 0.5) * CW
PY = (y + 0.5) * CH

flow_dir = np.array([1.0, 1.0]) / np.sqrt(2.0)
perp_dir = np.array([-flow_dir[1], flow_dir[0]])

BXp, BYp = 0.53 * W, 0.52 * H
Rp = 8.2 * CH

dx_px = PX - BXp
dy_px = PY - BYp
r_px = np.hypot(dx_px, dy_px)
ball_mask = r_px <= Rp

nx_s = np.where(ball_mask, dx_px / np.maximum(Rp, 1e-5), 0.0)
ny_s = np.where(ball_mask, dy_px / np.maximum(Rp, 1e-5), 0.0)
nz_s = np.sqrt(np.clip(1.0 - np.minimum(1.0, (r_px / Rp) ** 2), 0.0, 1.0))

L_key = np.array([-0.52, -0.54, 0.66])
L_key /= np.linalg.norm(L_key)
H_key = L_key + np.array([0.0, 0.0, 1.0])
H_key /= np.linalg.norm(H_key)

L_sec = np.array([0.16, -0.44, 0.88])
L_sec /= np.linalg.norm(L_sec)
H_sec = L_sec + np.array([0.0, 0.0, 1.0])
H_sec /= np.linalg.norm(H_sec)

diff = np.clip(nx_s * L_key[0] + ny_s * L_key[1] + nz_s * L_key[2], 0.0, 1.0)
spec1 = np.clip(nx_s * H_key[0] + ny_s * H_key[1] + nz_s * H_key[2], 0.0, 1.0) ** 24
spec2 = np.clip(nx_s * H_sec[0] + ny_s * H_sec[1] + nz_s * H_sec[2], 0.0, 1.0) ** 32
rim = ((1.0 - nz_s) ** 2.0) * np.clip(0.5 - 0.5 * (nx_s * flow_dir[0] + ny_s * flow_dir[1]), 0.0, 1.0)

steel_shade = np.clip(
    (0.10 + 0.56 * diff + 0.72 * spec1 + 0.34 * spec2 + 0.26 * rim) * (0.36 + 0.64 * nz_s),
    0.0,
    1.0,
)
ball_idx = np.clip((steel_shade * (NUM_STEEL - 1)).astype(int), 0, NUM_STEEL - 1)

s = dx_px * flow_dir[0] + dy_px * flow_dir[1]
n = dx_px * perp_dir[0] + dy_px * perp_dir[1]

LINE_SPACING = (W + H) * 0.5 / NUM_LINES
rng = np.random.default_rng(21)
LINE_OFFS = rng.random(512)


def flow_displacement(s_arr, n_arr, t):
    r_local = np.hypot(s_arr, n_arr)
    around_sphere = np.exp(-((s_arr / (1.9 * Rp)) ** 2)) * np.exp(-((np.abs(n_arr) / (2.3 * Rp)) ** 2))
    post_gate = 0.5 * (1.0 + np.tanh((s_arr - 0.05 * Rp) / (0.65 * Rp)))
    decay = np.exp(-np.maximum(s_arr, 0.0) / (6.2 * Rp))

    side_sign = np.sign(n_arr + 1e-6)
    part_around = side_sign * 0.82 * Rp * (0.62 * around_sphere + 0.68 * post_gate * decay)

    strouhal = 2.8
    vortex_wave = (
        0.52 * Rp
        * np.sin((s_arr / (1.55 * Rp)) - strouhal * t)
        * np.clip((s_arr - 0.35 * Rp) / (1.4 * Rp), 0.0, 1.0)
        * decay
        * np.exp(-((n_arr / (2.2 * Rp)) ** 2))
    )

    eddy = (
        0.24 * Rp
        * np.sin(s_arr * 0.030 - t * 1.3 + 1.0 * np.cos(n_arr * 0.026 + t * 0.75))
        * post_gate
        * np.exp(-np.maximum(s_arr, 0.0) / (7.5 * Rp))
    )

    disp = part_around + vortex_wave + eddy
    min_clear = np.maximum(0.0, (Rp * 1.10 - r_local)) * side_sign
    return disp + 0.4 * min_clear


def compute_frame(t: float):
    beat_pos = t / BEAT
    bar = int(beat_pos // 4) + 1
    beat = int(beat_pos % 4) + 1
    beat_frac = beat_pos % 1.0
    downbeat = (int(beat_pos) % 4) == 0
    speed_mult = 1.0 + 0.06 * np.exp(-beat_frac * 3.5) * (1.2 if downbeat else 1.0)

    eps = 4.0
    disp = flow_displacement(s, n, t)
    n_eff = n + disp

    disp_ds = (flow_displacement(s + eps, n, t) - flow_displacement(s - eps, n, t)) / (2.0 * eps)
    tang_x = flow_dir[0] + perp_dir[0] * disp_ds
    tang_y = flow_dir[1] + perp_dir[1] * disp_ds
    angle_deg = (np.degrees(np.arctan2(tang_y, tang_x))) % 180.0

    dir_idx = np.zeros(s.shape, dtype=int)
    dir_idx = np.where((angle_deg >= 68.0) & (angle_deg < 112.0), 1, dir_idx)
    dir_idx = np.where((angle_deg >= 112.0) & (angle_deg < 158.0), 2, dir_idx)
    dir_idx = np.where((angle_deg >= 158.0) | (angle_deg < 22.0), 3, dir_idx)

    u = n_eff / LINE_SPACING
    lid = np.floor(u).astype(int)
    dist_from_center = np.abs((u - lid) - 0.5)
    half_w = 0.38
    on_line = dist_from_center < half_w
    line_profile = np.clip(1.0 - (dist_from_center / half_w) ** 1.6, 0.0, 1.0)

    nose_stag = np.exp(-((s + 1.05 * Rp) / (0.75 * Rp)) ** 2) * np.exp(-((n / (1.15 * Rp)) ** 2))
    wake_zone = (s > 0.20 * Rp) * np.exp(-np.maximum(s, 0.0) / (6.2 * Rp)) * np.exp(-((n / (1.65 * Rp)) ** 2))

    local_speed = speed_mult * (1.0 - 0.32 * nose_stag - 0.22 * wake_zone)
    advect = (s / (1.8 * Rp)) + 0.85 * local_speed * t + LINE_OFFS[lid % 512]
    phase = advect % 1.0
    dash = phase < 0.96
    show = on_line & dash

    tail_taper = np.where(phase > 0.86, np.clip((1.0 - phase) / 0.14, 0.25, 1.0), 1.0)
    dir_idx = np.where(dash & (phase > 0.91), 4, dir_idx)

    spatial_grad = 0.06 + 0.26 * (PY / H) + 0.10 * (0.5 + 0.5 * np.sin(s * 0.008 - t * 0.7))
    g_val = spatial_grad + 0.18 * wake_zone

    # 1) Thicker incoming red streamline approaching from top-left to sphere front
    inc_half = INCOMING_THICKNESS * Rp
    incoming_dist = np.abs(n) / max(inc_half, 1e-4)
    incoming_mask = (np.abs(n) < inc_half) & (s <= -0.96 * Rp) & (s > -12.0 * Rp)
    incoming_strength = np.clip(1.0 - incoming_dist, 0.0, 1.0) * np.clip((s + 12.0 * Rp) / (2.0 * Rp), 0.0, 1.3)

    # 2) Correspondingly thicker red shell wrapping around the sphere after impact
    wrap_half = WRAP_THICKNESS * Rp
    wrap_center_r = (1.0 + 0.5 * WRAP_THICKNESS) * Rp
    wrap_radial_dist = np.abs(r_px - wrap_center_r) / max(wrap_half, 1e-4)
    wrap_mask = (
        (r_px > 0.96 * Rp)
        & (r_px < wrap_center_r + wrap_half)
        & (s >= -1.02 * Rp)
        & (s <= 1.02 * Rp)
    )
    wrap_strength = np.clip(1.0 - wrap_radial_dist, 0.0, 1)

    # 3) Correspondingly thicker post-impact red wake branches downstream
    wake_half = WAKE_THICKNESS * Rp
    wake_dist = np.abs(np.abs(n_eff) - 0.95 * Rp) / max(wake_half, 1e-4)
    wake_mask = (s > 0.96 * Rp) & (s < 9.0 * Rp) & (np.abs(np.abs(n_eff) - 0.95 * Rp) < wake_half)
    wake_strength = np.clip(1.0 - wake_dist, 0.0, 1.0) * np.clip((9.0 * Rp - s) / (2.5 * Rp), 0.0, 1.0)

    red_path_strength = np.maximum.reduce([incoming_strength, wrap_strength, wake_strength])
    red_path_active = (incoming_mask | wrap_mask | wake_mask) & (~ball_mask)

    g_val = np.where(
        red_path_active,
        g_val * (1.0 - 0.85 * red_path_strength) + 0.65 * (0.85 * red_path_strength),
        g_val,
    )

    # Smooth light-red -> orange -> yellow gradient between the red branches after hitting the sphere
    post_hit_gate = 0.5 * (1.0 + np.tanh((s + 0.35 * Rp) / (0.55 * Rp)))
    downstream_fade = np.clip((9.5 * Rp - s) / (3.0 * Rp), 0.0, 1.0)
    between_half_width = np.maximum(0.25 * Rp, 0.92 * Rp * (1.0 - 0.22 * np.clip(s / (7.5 * Rp), 0.0, 1.5)))
    between_weight = np.clip(
        post_hit_gate
        * downstream_fade
        * np.clip(1.0 - (np.abs(n_eff) / np.maximum(between_half_width, 1e-4)) ** 1.4, 0.0, 1.0),
        0.0,
        1.0,
    )
    between_active = (between_weight > 0.08) & (s > -0.45 * Rp) & (s < 9.5 * Rp) & (~ball_mask) & (~red_path_active)

    oy_progress = np.clip((s + 0.2 * Rp) / (5.5 * Rp), 0.0, 1.0)
    oy_shimmer = 0.04 * np.sin(s * 0.035 - t * 1.8 + n * 0.025)
    target_oy_grad = np.clip(0.82 + 0.18 * oy_progress + oy_shimmer, 0.80, 1.0)

    g_val = np.where(
        between_active,
        g_val * (1.0 - 0.88 * between_weight) + target_oy_grad * (0.88 * between_weight),
        g_val,
    )

    show = (show | red_path_active | (between_active & on_line)) & (~ball_mask)

    combined_strength = np.clip(
        line_profile * tail_taper * (0.72 + 0.28 * (PY / H))
        + 0.35 * red_path_strength
        + 0.28 * between_weight,
        0.05,
        1.0,
    )
    grad_idx = np.clip((g_val * (GRAD_STEPS - 1)).astype(int), 0, GRAD_STEPS - 1)
    shade_idx = np.clip((combined_strength * (SHADE_STEPS - 1)).astype(int), 0, SHADE_STEPS - 1)

    return show, dir_idx, grad_idx, shade_idx, bar, beat


def main():
    t = 0.0
    running = True
    os.makedirs("frames", exist_ok=True)
    frame = 0
    TOTAL = round(30 * BEAT * 8)   # 8 beats a 30 fps ≈ 3.8 s, así el bucle cierra en un tiempo
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        t += 1.0 / 30.0
        show, dir_idx, grad_idx, shade_idx, bar, beat = compute_frame(t)

        screen.fill(BG_COLOR)

        rr, cc = np.nonzero(show)
        if len(rr) > 0:
            ds = dir_idx[rr, cc].tolist()
            gs = grad_idx[rr, cc].tolist()
            ss = shade_idx[rr, cc].tolist()
            for r, c, d_i, g_i, s_i in zip(rr.tolist(), cc.tolist(), ds, gs, ss):
                screen.blit(flow_glyphs[d_i][g_i][s_i], (c * CW, r * CH))

        br, bc = np.nonzero(ball_mask)
        if len(br) > 0:
            b_idxs = ball_idx[br, bc].tolist()
            for r, c, idx in zip(br.tolist(), bc.tolist(), b_idxs):
                screen.blit(steel_glyphs[idx], (c * CW, r * CH))

        hud_color = (242, 206, 66)
        screen.blit(hud.render("THICK RED FLOW -> WRAP -> ORANGE/YELLOW WAKE", True, hud_color), (24, 14))
        screen.blit(hud.render("STEEL SPHERE", True, hud_color), (W - 140, 14))
        screen.blit(hud.render(f"{BPM} BPM   BAR {bar}  BEAT {beat}", True, (220, 200, 245)), (24, H - 24))

        pygame.display.flip()
        pygame.image.save(screen, f"frames/f{frame:04d}.png")
        frame += 1
        if frame >= TOTAL:
            running = False
        clock.tick(30)

    pygame.quit()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        pygame.quit()
        sys.exit(1)
