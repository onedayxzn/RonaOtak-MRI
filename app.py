"""Interactive web UI for Brain Tumor MRI analysis."""

from pathlib import Path

import gradio as gr
import numpy as np

from model.multitask_model import (
    get_device,
    load_multitask_checkpoint,
    predict_mri,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_ROOT / "model" / "best_multitask_brisc.pt"

DEVICE = get_device()
MODEL, _, _ = load_multitask_checkpoint(CHECKPOINT_PATH, DEVICE)

LABEL_DISPLAY = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "no_tumor": "Normal (Tidak Ada Tumor)",
    "pituitary": "Pituitary",
}

GOOGLE_FONTS_HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bodoni+Moda:opsz,wght@6..96,400;6..96,700&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@400;500;600&display=swap" rel="stylesheet">
"""

CAPSULE_CSS = """
:root {
    color-scheme: light !important;
    --bg: #F5F5F0;
    --surface-card: #F5F5F0;
    --fg: #1A1A1A;
    --ink: #1A1A1A;
    --coral: #E85D4E;
    --lime: #C4D94E;
    --lavender: #C5B5E0;
    --sky: #8BB4F7;
    --violet: #A06CE8;
    --yellow: #F2D160;
    --peach: #F5B895;
    --mint: #A8E6CF;

    --font-display: 'Bodoni Moda', Georgia, serif;
    --font-body: 'Space Grotesk', system-ui, sans-serif;
    --font-mono: 'JetBrains Mono', monospace;

    --radius-sm: 999px;
    --shadow-card: 0 2px 12px rgba(26, 26, 26, 0.06);
    --shadow-lift: 0 8px 20px rgba(26, 26, 26, 0.14);
    --transition-fast: 200ms ease-out;
    --transition-entry: 420ms ease-out;

    --body-background-fill: var(--bg) !important;
    --background-fill-primary: var(--bg) !important;
    --background-fill-secondary: var(--bg) !important;
    --block-background-fill: var(--surface-card) !important;
    --block-label-background-fill: var(--surface-card) !important;
    --block-label-text-color: var(--fg) !important;
    --block-title-text-color: var(--fg) !important;
    --body-text-color: var(--fg) !important;
    --body-text-color-subdued: var(--fg) !important;
    --input-background-fill: var(--surface-card) !important;
    --panel-background-fill: var(--surface-card) !important;
    --border-color-primary: var(--violet) !important;
    --block-border-color: var(--violet) !important;
    --color-accent: var(--coral) !important;
}

/* Dark Mode Palette (charcoal, never pure #000000) */
html[data-capsule-theme="dark"],
html[data-capsule-theme="dark"] body,
html[data-capsule-theme="dark"] gradio-app,
html[data-capsule-theme="dark"] .dark,
html[data-capsule-theme="dark"] .gradio-container {
    color-scheme: dark !important;
    --bg: #18181D;
    --surface-card: #212128;
    --fg: #F5F5F0;
    --shadow-card: 0 2px 14px rgba(10, 10, 14, 0.35);
    --shadow-lift: 0 8px 24px rgba(10, 10, 14, 0.5);

    --body-background-fill: #18181D !important;
    --background-fill-primary: #18181D !important;
    --background-fill-secondary: #18181D !important;
    --block-background-fill: #212128 !important;
    --block-label-background-fill: #212128 !important;
    --block-label-text-color: #F5F5F0 !important;
    --block-title-text-color: #F5F5F0 !important;
    --body-text-color: #F5F5F0 !important;
    --body-text-color-subdued: #F5F5F0 !important;
    --input-background-fill: #212128 !important;
    --panel-background-fill: #212128 !important;
}

@keyframes capsule-fade-up {
    from { opacity: 0; transform: translateY(16px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes capsule-shimmer {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

html, body, gradio-app, .dark, .dark .gradio-container {
    background: var(--bg) !important;
    background-color: var(--bg) !important;
    color: var(--fg) !important;
    font-family: var(--font-body) !important;
    font-size: 1rem;
    line-height: 1.6;
    margin: 0 !important;
    overflow-x: hidden !important;
    transition: background-color var(--transition-fast), color var(--transition-fast);
}

gradio-app {
    min-height: 100dvh !important;
    width: 100% !important;
}

.gradio-container {
    background-color: var(--bg) !important;
    color: var(--fg) !important;
    font-family: var(--font-body) !important;
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 auto !important;
    padding: 1rem 2rem !important;
    box-sizing: border-box !important;
}

/* Hide Gradio built-in footer */
.gradio-container > footer,
footer[class*="svelte"] {
    display: none !important;
}

/* Hero Header */
.capsule-hero {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.5rem;
    background-color: var(--surface-card) !important;
    border: 1px solid var(--fg) !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.85rem 2.25rem !important;
    margin-bottom: 1rem !important;
    box-shadow: var(--shadow-card) !important;
    animation: capsule-fade-up var(--transition-entry);
}

.capsule-hero-title {
    font-family: var(--font-display) !important;
    font-size: clamp(1.65rem, 2.6vw, 2.15rem) !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
    letter-spacing: -0.02em;
    color: var(--fg) !important;
    margin: 0 0 0.2rem 0 !important;
    padding-bottom: 0.05em;
}

.capsule-hero-body {
    font-family: var(--font-body);
    font-size: 0.95rem;
    line-height: 1.5;
    color: var(--fg) !important;
    max-width: 72ch;
    margin: 0;
}

/* Top-Right Compact Icon Toggle */
.capsule-icon-btn {
    flex-shrink: 0;
    width: 44px;
    height: 44px;
    border-radius: var(--radius-sm);
    border: 1px solid var(--ink);
    background-color: var(--lime);
    color: var(--ink);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    box-shadow: var(--shadow-card);
    transition: transform var(--transition-fast), box-shadow var(--transition-fast), background-color var(--transition-fast);
}

.capsule-icon-btn:hover {
    transform: translateY(-1px);
    box-shadow: var(--shadow-lift);
}

.capsule-icon-btn:focus-visible {
    outline: 2px solid var(--sky);
    outline-offset: 2px;
}

.capsule-icon-btn .icon-sun { display: none !important; }
.capsule-icon-btn .icon-moon { display: inline-flex !important; }

html[data-capsule-theme="dark"] .capsule-icon-btn {
    background-color: var(--lavender);
    color: var(--ink);
}

html[data-capsule-theme="dark"] .capsule-icon-btn .icon-sun { display: inline-flex !important; }
html[data-capsule-theme="dark"] .capsule-icon-btn .icon-moon { display: none !important; }

/* Balanced 2-Column Main Workspace */
.capsule-main {
    position: relative;
    z-index: 0;
    gap: 1.5rem !important;
    align-items: stretch !important;
}

.capsule-main > div {
    min-width: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 0.85rem !important;
}

.capsule-col-left > div:last-child {
    margin-top: auto !important;
}

.capsule-col-right > div:last-child {
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
}

/* Gradio Blocks Surface Overrides */
.gradio-container .block,
.gradio-container .form,
.gradio-container .panel,
.gradio-container .gr-box,
.gradio-container .gr-panel,
.gradio-container .gr-form,
.gradio-container [data-testid="image"] {
    background-color: var(--surface-card) !important;
    color: var(--fg) !important;
    border-color: var(--violet) !important;
    border-radius: 24px !important;
    overflow: visible !important;
}

.gradio-container [data-testid="image"] .upload-container,
.gradio-container [data-testid="image"] .wrap,
.gradio-container [data-testid="image"] button,
.gradio-container [data-testid="image"] span,
.gradio-container [data-testid="image"] p,
.gradio-container [data-testid="image"] svg,
.gradio-container .accordion * {
    background-color: transparent !important;
    color: var(--fg) !important;
}

.gradio-container [data-testid="image"] img {
    border-radius: 16px !important;
    object-fit: contain !important;
}

.gradio-container [data-testid="label"] dt,
.gradio-container [data-testid="label"] dd,
.gradio-container [data-testid="label"] span,
.gradio-container [data-testid="label"] h2,
.gradio-container .output-class dt,
.gradio-container .output-class dd,
.gradio-container .output-class span {
    color: var(--fg) !important;
}

.gradio-container [data-testid="label"] .bar,
.gradio-container .output-class .bar {
    background-color: var(--sky) !important;
    border-radius: var(--radius-sm) !important;
}

.gradio-container .label-wrap,
.gradio-container [data-testid="block-label"] {
    background-color: var(--surface-card) !important;
    color: var(--fg) !important;
    border-color: var(--violet) !important;
    border-radius: 12px !important;
    padding: 2px 10px !important;
}

.gradio-container label,
.gradio-container label span,
.gradio-container .label-wrap span,
.gradio-container .gr-block-label,
.gradio-container .min-max,
.gradio-container .range-label {
    font-family: var(--font-body) !important;
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    color: var(--fg) !important;
    background-color: transparent !important;
}

.capsule-section-title {
    font-family: var(--font-display) !important;
    font-size: 1.35rem !important;
    font-weight: 700 !important;
    color: var(--fg) !important;
    margin: 0 !important;
}

/* Sliders */
.gradio-container input[type="range"] {
    accent-color: var(--coral) !important;
}

.gradio-container input[type="number"] {
    background-color: var(--bg) !important;
    color: var(--fg) !important;
    border: 1px solid var(--violet) !important;
    border-radius: var(--radius-sm) !important;
    font-family: var(--font-mono) !important;
    min-width: 68px !important;
    padding: 4px 10px !important;
}

/* Primary & Secondary Buttons */
.capsule-btn-primary button,
button.primary {
    background-color: var(--coral) !important;
    color: var(--ink) !important;
    border: 1px solid var(--ink) !important;
    border-radius: var(--radius-sm) !important;
    padding: 12px 20px !important;
    font-family: var(--font-body) !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    box-shadow: var(--shadow-card) !important;
    transition: transform var(--transition-fast), box-shadow var(--transition-fast), filter var(--transition-fast) !important;
}

.capsule-btn-primary button:hover:not(:disabled),
button.primary:hover:not(:disabled) {
    filter: brightness(0.92);
    box-shadow: var(--shadow-lift) !important;
    transform: translateY(-1px);
}

.capsule-btn-primary button:active:not(:disabled),
button.primary:active:not(:disabled) {
    transform: translateY(1px);
}

.capsule-btn-secondary button,
button.secondary {
    background-color: var(--surface-card) !important;
    color: var(--fg) !important;
    border: 1.5px solid var(--violet) !important;
    border-radius: var(--radius-sm) !important;
    padding: 12px 20px !important;
    font-family: var(--font-body) !important;
    font-weight: 500 !important;
    font-size: 0.95rem !important;
    transition: background-color var(--transition-fast), color var(--transition-fast) !important;
}

.capsule-btn-secondary button:hover:not(:disabled),
button.secondary:hover:not(:disabled) {
    background-color: var(--lavender) !important;
    color: var(--ink) !important;
}

/* Focus & Disabled States */
.gradio-container button:focus-visible,
.gradio-container input:focus-visible,
.gradio-container select:focus-visible,
.gradio-container textarea:focus-visible {
    outline: 2px solid var(--sky) !important;
    outline-offset: 2px !important;
}

.gradio-container button:disabled,
.gradio-container input:disabled {
    opacity: 0.48 !important;
    cursor: not-allowed !important;
}

/* Asymmetric Results & Empty State Cards */
.capsule-results-stack {
    display: flex;
    flex-direction: column;
    gap: 0.625rem;
    animation: capsule-fade-up var(--transition-entry);
}

.capsule-stat-hero {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    background-color: var(--mint);
    border: 1px solid var(--ink);
    border-radius: var(--radius-sm);
    padding: 0.8rem 1.75rem;
    box-shadow: var(--shadow-card);
    color: var(--ink) !important;
}

.capsule-stat-hero.is-empty {
    background-color: var(--surface-card);
    border-color: var(--violet);
    color: var(--fg) !important;
}

.capsule-stat-hero.is-empty .capsule-stat-label,
.capsule-stat-hero.is-empty .capsule-stat-value {
    color: var(--fg) !important;
}

.capsule-stat-pair {
    display: grid;
    grid-template-columns: 1.2fr 1fr;
    gap: 0.625rem;
}

.capsule-stat-pill {
    background-color: var(--surface-card);
    border: 1px solid var(--ink);
    border-radius: var(--radius-sm);
    padding: 0.7rem 1.75rem;
    box-shadow: var(--shadow-card);
    color: var(--ink) !important;
}

.capsule-stat-pill.is-yellow { background-color: var(--yellow); }
.capsule-stat-pill.is-lavender { background-color: var(--lavender); }

.capsule-stat-pill.is-muted {
    background-color: var(--surface-card);
    border-color: var(--violet);
    color: var(--fg) !important;
}

.capsule-stat-pill.is-muted .capsule-stat-label,
.capsule-stat-pill.is-muted .capsule-mono {
    color: var(--fg) !important;
}

.capsule-stat-label {
    font-family: var(--font-body);
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--ink);
}

.capsule-stat-value {
    font-family: var(--font-display);
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--ink);
    line-height: 1.2;
}

.capsule-mono {
    font-family: var(--font-mono) !important;
    font-size: 1.15rem !important;
    font-weight: 500 !important;
    color: var(--ink);
}

.capsule-badge-done {
    background-color: var(--lime);
    color: var(--ink) !important;
    border: 1px solid var(--ink);
    border-radius: var(--radius-sm);
    padding: 0.3rem 0.85rem;
    font-size: 0.8rem;
    font-weight: 600;
    white-space: nowrap;
}

.capsule-badge-wait {
    background-color: var(--peach);
    color: var(--ink) !important;
    border: 1px solid var(--ink);
    border-radius: var(--radius-sm);
    padding: 0.3rem 0.85rem;
    font-size: 0.8rem;
    font-weight: 600;
    white-space: nowrap;
}

.capsule-error-state {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    background-color: var(--coral);
    color: var(--ink) !important;
    border: 1px solid var(--ink);
    border-radius: var(--radius-sm);
    padding: 0.875rem 1.25rem;
    font-family: var(--font-body);
    font-size: 0.9rem;
    font-weight: 500;
}

/* Shimmer Loading State */
.gradio-container .eta-bar,
.gradio-container .progress-bar,
.gradio-container .generating {
    background: linear-gradient(90deg, var(--surface-card) 25%, var(--lavender) 50%, var(--surface-card) 75%) !important;
    background-size: 200% 100% !important;
    animation: capsule-shimmer 1.4s infinite linear !important;
    border-radius: var(--radius-sm) !important;
}

.gradio-container .wrap .spinner,
.gradio-container svg.animate-spin {
    display: none !important;
}

/* Footer */
.capsule-footer {
    margin-top: 0.85rem;
    padding: 0.7rem 1.75rem;
    background-color: var(--surface-card);
    border: 1px solid var(--violet);
    border-radius: var(--radius-sm);
    text-align: center;
    font-family: var(--font-body);
    font-size: 0.85rem;
    color: var(--fg) !important;
}

/* Mobile Collapse (< 768px, verified for 360px) */
@media (max-width: 768px) {
    .gradio-container {
        padding: 0.75rem !important;
    }
    .capsule-hero {
        border-radius: 28px !important;
        padding: 1rem 1.25rem !important;
    }
    .capsule-stat-hero {
        flex-direction: column;
        align-items: flex-start;
        border-radius: 24px;
    }
    .capsule-stat-pair {
        grid-template-columns: 1fr;
    }
    .capsule-stat-pill,
    .capsule-error-state,
    .capsule-footer {
        border-radius: 24px;
    }
}
"""

MOON_ICON_SVG = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>
</svg>
"""

SUN_ICON_SVG = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <circle cx="12" cy="12" r="4"/>
  <path d="M12 2v2"/><path d="M12 20v2"/>
  <path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/>
  <path d="M2 12h2"/><path d="M20 12h2"/>
  <path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>
</svg>
"""

ALERT_ICON_SVG = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#1A1A1A" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <circle cx="12" cy="12" r="10"/>
  <line x1="12" y1="8" x2="12" y2="12"/>
  <line x1="12" y1="16" x2="12.01" y2="16"/>
</svg>
"""

EMPTY_STATE_HTML = """
<div class="capsule-results-stack" role="status">
  <div class="capsule-stat-hero is-empty">
    <div>
      <div class="capsule-stat-label">Kondisi Terdeteksi</div>
      <div class="capsule-stat-value">Menunggu Citra MRI</div>
    </div>
    <span class="capsule-badge-wait">Siap Dianalisis</span>
  </div>
  <div class="capsule-stat-pair">
    <div class="capsule-stat-pill is-muted">
      <div class="capsule-stat-label">Tingkat Keyakinan</div>
      <div class="capsule-mono">—</div>
    </div>
    <div class="capsule-stat-pill is-muted">
      <div class="capsule-stat-label">Estimasi Area</div>
      <div class="capsule-mono">—</div>
    </div>
  </div>
</div>
"""


def _format_error_html(message: str) -> str:
    return f"""
    <div class="capsule-error-state" role="alert">
      {ALERT_ICON_SVG}
      <span>{message}</span>
    </div>
    """


def _format_results_html(pred_label: str, pred_conf: float, tumor_area_pct: float) -> str:
    display_name = LABEL_DISPLAY.get(pred_label, pred_label)
    return f"""
    <div class="capsule-results-stack">
      <div class="capsule-stat-hero">
        <div>
          <div class="capsule-stat-label">Kondisi Terdeteksi</div>
          <div class="capsule-stat-value">{display_name}</div>
        </div>
        <span class="capsule-badge-done">Selesai</span>
      </div>
      <div class="capsule-stat-pair">
        <div class="capsule-stat-pill is-yellow">
          <div class="capsule-stat-label">Tingkat Keyakinan</div>
          <div class="capsule-mono">{pred_conf * 100:.1f}%</div>
        </div>
        <div class="capsule-stat-pill is-lavender">
          <div class="capsule-stat-label">Estimasi Area</div>
          <div class="capsule-mono">{tumor_area_pct:.2f}%</div>
        </div>
      </div>
    </div>
    """


def run_inference(
    image: np.ndarray | None,
    threshold: float,
    overlay_alpha: float,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, float] | None, str]:
    """Handle inference request for an uploaded MRI image."""
    if image is None:
        return (
            None,
            None,
            None,
            _format_error_html("Silakan unggah citra MRI terlebih dahulu sebelum memulai analisis."),
        )

    result = predict_mri(
        model=MODEL,
        image_rgb=image,
        device=DEVICE,
        threshold=threshold,
        overlay_alpha=overlay_alpha,
    )

    display_probs = {
        LABEL_DISPLAY.get(k, k): v
        for k, v in result["probabilities"].items()
    }
    results_html = _format_results_html(
        pred_label=result["pred_label"],
        pred_conf=result["pred_conf"],
        tumor_area_pct=result["tumor_area_pct"],
    )

    return (
        result["overlay_image"],
        result["binary_mask"],
        display_probs,
        results_html,
    )


def build_ui() -> tuple[gr.Blocks, gr.themes.Base]:
    """Construct the Gradio Blocks interface."""
    theme = gr.themes.Base(
        primary_hue="rose",
        secondary_hue="violet",
        neutral_hue="stone",
        font=gr.themes.GoogleFont("Space Grotesk"),
        font_mono=gr.themes.GoogleFont("JetBrains Mono"),
    ).set(
        body_background_fill="#F5F5F0",
        body_background_fill_dark="#18181D",
        body_text_color="#1A1A1A",
        body_text_color_dark="#F5F5F0",
        block_background_fill="#F5F5F0",
        block_background_fill_dark="#212128",
        block_label_background_fill="#F5F5F0",
        block_label_background_fill_dark="#212128",
        block_label_text_color="#1A1A1A",
        block_label_text_color_dark="#F5F5F0",
        block_border_color="#A06CE8",
        block_border_color_dark="#A06CE8",
        block_border_width="1px",
        input_background_fill="#F5F5F0",
        input_background_fill_dark="#212128",
        panel_background_fill="#F5F5F0",
        panel_background_fill_dark="#212128",
        button_primary_background_fill="#E85D4E",
        button_primary_background_fill_dark="#E85D4E",
        button_primary_text_color="#1A1A1A",
        button_primary_text_color_dark="#1A1A1A",
        button_secondary_background_fill="#F5F5F0",
        button_secondary_background_fill_dark="#212128",
        button_secondary_border_color="#A06CE8",
        button_secondary_border_color_dark="#A06CE8",
        button_secondary_text_color="#1A1A1A",
        button_secondary_text_color_dark="#F5F5F0",
    )

    with gr.Blocks(
        title="Analisis Tumor Otak MRI",
    ) as demo:
        gr.HTML(
            value=f"""
            <header class="capsule-hero">
              <div>
                <h1 class="capsule-hero-title">Analisis Tumor Otak MRI</h1>
                <p class="capsule-hero-body">
                  Unggah citra MRI otak untuk memeriksa kondisi jaringan dan memvisualisasikan area anomali.
                </p>
              </div>
              <button
                id="capsule-theme-icon-btn"
                type="button"
                class="capsule-icon-btn"
                aria-label="Ganti mode terang atau gelap"
                title="Ganti mode terang / gelap"
              >
                <span class="icon-moon">{MOON_ICON_SVG}</span>
                <span class="icon-sun">{SUN_ICON_SVG}</span>
              </button>
            </header>
            """,
            js_on_load="""
            function applyTheme(mode) {
                const isDark = mode === 'dark';
                if (isDark) {
                    document.documentElement.setAttribute('data-capsule-theme', 'dark');
                } else {
                    document.documentElement.removeAttribute('data-capsule-theme');
                }
                localStorage.setItem('capsule-theme', mode);
                const moon = element.querySelector('.icon-moon');
                const sun = element.querySelector('.icon-sun');
                if (moon) moon.style.setProperty('display', isDark ? 'none' : 'inline-flex', 'important');
                if (sun) sun.style.setProperty('display', isDark ? 'inline-flex' : 'none', 'important');
            }
            applyTheme(localStorage.getItem('capsule-theme') || 'light');
            const btn = element.querySelector('#capsule-theme-icon-btn');
            if (btn) {
                btn.addEventListener('click', () => {
                    const isDark = document.documentElement.getAttribute('data-capsule-theme') === 'dark';
                    applyTheme(isDark ? 'light' : 'dark');
                });
            }
            """,
        )

        with gr.Row(equal_height=True, elem_classes=["capsule-main"]):
            with gr.Column(scale=5, elem_classes=["capsule-col-left"]):
                gr.HTML('<h2 class="capsule-section-title">Input &amp; Pengaturan</h2>')
                input_image = gr.Image(
                    type="numpy",
                    label="Citra MRI Otak",
                    height=260,
                )
                with gr.Accordion("Pengaturan Visualisasi", open=True):
                    threshold_slider = gr.Slider(
                        minimum=0.1,
                        maximum=0.9,
                        value=0.5,
                        step=0.05,
                        label="Sensitivitas Deteksi Area",
                    )
                    alpha_slider = gr.Slider(
                        minimum=0.0,
                        maximum=1.0,
                        value=0.45,
                        step=0.05,
                        label="Transparansi Sorotan",
                    )
                with gr.Row():
                    submit_btn = gr.Button(
                        "Analisis Citra",
                        variant="primary",
                        elem_classes=["capsule-btn-primary"],
                    )
                    clear_btn = gr.ClearButton(
                        components=[input_image],
                        value="Reset",
                        variant="secondary",
                        elem_classes=["capsule-btn-secondary"],
                    )

            with gr.Column(scale=7, elem_classes=["capsule-col-right"]):
                gr.HTML('<h2 class="capsule-section-title">Hasil Analisis</h2>')
                results_output = gr.HTML(value=EMPTY_STATE_HTML)
                with gr.Row():
                    overlay_output = gr.Image(
                        type="numpy",
                        label="Overlay Visual",
                        height=215,
                    )
                    mask_output = gr.Image(
                        type="numpy",
                        label="Mask Biner",
                        height=215,
                    )
                prob_output = gr.Label(
                    num_top_classes=4,
                    label="Distribusi Probabilitas",
                )

        gr.HTML(
            """
            <div class="capsule-footer">
              Hasil visualisasi ini ditujukan sebagai alat bantu analisis citra dan
              tidak menggantikan diagnosis dokter spesialis.
            </div>
            """
        )

        clear_btn.add([prob_output, overlay_output, mask_output])
        clear_btn.click(fn=lambda: EMPTY_STATE_HTML, outputs=[results_output])

        submit_btn.click(
            fn=run_inference,
            inputs=[input_image, threshold_slider, alpha_slider],
            outputs=[overlay_output, mask_output, prob_output, results_output],
        )

    return demo, theme


demo, capsule_theme = build_ui()

if __name__ == "__main__":
    demo.launch(
        theme=capsule_theme,
        css=CAPSULE_CSS,
        head=GOOGLE_FONTS_HEAD,
    )
