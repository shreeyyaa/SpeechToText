"""Theme, stylesheet and small browser-side scripts for the web UI."""

from pathlib import Path

import gradio as gr

STATIC = Path(__file__).resolve().parent / "static"
CSS = (STATIC / "style.css").read_text(encoding="utf-8")

THEME = gr.themes.Base(
    primary_hue="violet", secondary_hue="indigo", neutral_hue="slate",
    font=[gr.themes.GoogleFont("Manrope"), "ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"],
    radius_size="lg",
).set(
    body_background_fill="#06070f", body_background_fill_dark="#06070f",
    body_text_color="#eef0ff", body_text_color_dark="#eef0ff",
    body_text_color_subdued="#9a9cc0", body_text_color_subdued_dark="#9a9cc0",
    block_background_fill="transparent", block_background_fill_dark="transparent",
    block_border_width="0px", block_label_text_color="#c4b5fd", block_label_text_color_dark="#c4b5fd",
    block_label_background_fill="rgba(168,85,247,.16)", block_label_background_fill_dark="rgba(168,85,247,.16)",
    input_background_fill="rgba(255,255,255,.06)", input_background_fill_dark="rgba(255,255,255,.06)",
    border_color_primary="rgba(255,255,255,.08)", border_color_primary_dark="rgba(255,255,255,.08)",
    color_accent_soft="rgba(168,85,247,.18)", color_accent_soft_dark="rgba(168,85,247,.18)",
    background_fill_primary="#0b0c1d", background_fill_primary_dark="#0b0c1d",
    background_fill_secondary="#11122a", background_fill_secondary_dark="#11122a",
)

# Always dark: the design is dark-only, independent of the visitor's OS setting.
HEAD_JS = """
() => {
  document.body.classList.add('dark');
  document.documentElement.style.colorScheme = 'dark';
}
"""

# Copy transcript to the clipboard (with fallback) and flash the button.
COPY_JS = """
(text) => {
  const btn = document.querySelector('#copy-btn');
  const flash = (ok) => {
    if (!btn) return;
    const old = btn.dataset.label || btn.innerText;
    btn.dataset.label = old;
    btn.innerText = ok ? '✓  Copied to clipboard' : 'Nothing to copy yet';
    btn.classList.add('copied');
    setTimeout(() => { btn.innerText = old; btn.classList.remove('copied'); }, 1600);
  };
  if (!text) { flash(false); return []; }
  const fallback = () => {
    const ta = document.createElement('textarea');
    ta.value = text; ta.style.position = 'fixed'; ta.style.opacity = '0';
    document.body.appendChild(ta); ta.select();
    try { document.execCommand('copy'); } finally { ta.remove(); }
  };
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(() => flash(true), () => { fallback(); flash(true); });
  } else { fallback(); flash(true); }
  return [];
}
"""
