"""HTML building blocks for the web UI. Pure functions: data in, HTML string out."""

from html import escape

# Minimal line icons (24x24, stroke = currentColor)
_ICON_PATHS = {
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
    "format": '<path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "wave": '<path d="M2 12h2M6 8v8M10 5v14M14 8v8M18 10v4M22 12h-2"/>',
    "channels": '<path d="M3 10v4M7 7v10M17 7v10M21 10v4"/><path d="M11 12h2"/>',
    "disk": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M7 4v5h8V4M8 15h8"/>',
    "globe": '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    "words": '<path d="M4 6h16M4 12h10M4 18h13"/>',
    "timer": '<circle cx="12" cy="13" r="8"/><path d="M12 9v4l2 2M9 2h6"/>',
    "sparkles": '<path d="M12 3l1.8 4.6L18 9l-4.2 1.4L12 15l-1.8-4.6L6 9l4.2-1.4z"/><path d="M19 15l.8 2 2 .8-2 .8-.8 2-.8-2-2-.8 2-.8z"/>',
    "mic": '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
    "upload": '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
    "shield": '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M9 12l2 2 4-4"/>',
}


def icon(name, size=18):
    return (f'<svg class="ico" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
            f'stroke-linejoin="round" aria-hidden="true">{_ICON_PATHS[name]}</svg>')


def fmt_time(seconds):
    seconds = max(0, int(round(seconds or 0)))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def fmt_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


LOGO = ('<svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">'
        '<defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#a855f7"/><stop offset="1" stop-color="#22d3ee"/>'
        '</linearGradient></defs><circle cx="17" cy="17" r="17" fill="url(#lg)"/>'
        '<g stroke="#fff" stroke-width="2.4" stroke-linecap="round">'
        '<path d="M10 14v6M14 11v12M18 9v16M22 12v10M26 15v4"/></g></svg>')


# ---------------------------------------------------------------------------
# Page sections
# ---------------------------------------------------------------------------
def header(transcriber):
    return f"""
<header class="topbar" id="top">
  <a class="brand" href="#top">{LOGO}<span>Speech<span class="brand-to">To</span>Text</span></a>
  <nav class="nav">
    <a href="#studio">Studio</a><a href="#how">How it works</a><a href="#about">About</a>
  </nav>
  {mode_pill(transcriber)}
</header>"""


def mode_pill(transcriber):
    """Status pill: amber "Model not trained yet" or green "Model live"."""
    cls = "live" if transcriber.is_ready else "placeholder"
    return (f'<span class="mode-pill {cls}" title="{escape(transcriber.details)}">'
            f'<i></i>{escape(transcriber.short_name)}</span>')


def model_card(transcriber):
    """Sidebar card describing the loaded checkpoint (or why there is none)."""
    if transcriber.is_ready:
        return (f'<div class="model-card"><b>Model · ready</b>{escape(transcriber.name)}<br>'
                f'{escape(transcriber.details)}<br>CNN + BiGRU + CTC · trained from scratch</div>')
    return (f'<div class="model-card"><b>Model · not trained yet</b>{escape(transcriber.reason)}'
            f'</div>')


def hero():
    return f"""
<section class="hero">
  <span class="eyebrow">{icon('shield', 14)} Built from scratch · no pretrained models · no speech APIs</span>
  <h1>Turn Your Voice <span class="grad">Into Text</span></h1>
  <p>Drop in a recording or speak into your microphone. Our own CNN + BiGRU + CTC
     network turns speech into clean, copy-ready text.</p>
  <div class="hero-stats">
    <div><b>3.37M</b><span>parameters</span></div>
    <div><b>16 kHz</b><span>audio pipeline</span></div>
    <div><b>WAV · FLAC · MP3</b><span>formats</span></div>
  </div>
</section>"""


def panel_title(title, subtitle=""):
    sub = f"<span>{escape(subtitle)}</span>" if subtitle else ""
    return f'<div class="panel-title"><h3>{escape(title)}</h3>{sub}</div>'


def _info_row(icon_name, label, value, muted=False):
    return (f'<div class="info-row"><div class="tile">{icon(icon_name)}</div>'
            f'<div><small>{escape(label)}</small>'
            f'<strong class="{"muted" if muted else ""}">{escape(value)}</strong></div></div>')


def details_panel(info):
    """Left sidebar: file information."""
    if not info:
        rows = [("file", "File", "No audio yet"), ("format", "Format", "—"),
                ("clock", "Duration", "—"), ("wave", "Sample rate", "—"),
                ("channels", "Channels", "—"), ("disk", "Size", "—")]
        body = "".join(_info_row(i, l, v, muted=True) for i, l, v in rows)
    elif "error" in info:
        body = (_info_row("file", "File", info["name"])
                + f'<div class="alert">{escape(info["error"])}</div>')
    else:
        ch = {1: "Mono", 2: "Stereo"}.get(info["channels"], f'{info["channels"]} channels')
        sr = f'{info["sample_rate"] / 1000:g} kHz'
        if info["sample_rate"] != 16000:
            sr += " → 16 kHz"
        body = "".join([
            _info_row("file", "File", info["name"]),
            _info_row("format", "Format", info["format"]),
            _info_row("clock", "Duration", f'{fmt_time(info["duration"])} ({info["duration"]:.1f} s)'),
            _info_row("wave", "Sample rate", sr),
            _info_row("channels", "Channels", ch + (" → mono" if info["channels"] > 1 else "")),
            _info_row("disk", "Size", fmt_size(info["size"])),
        ])
    return f'<div class="details">{panel_title("Audio details")}{body}</div>'


def waveform(info):
    """Player-style waveform strip with time labels (like a timeline)."""
    if not info or "error" in info or not info.get("peaks"):
        bars = "".join(f'<i style="height:{8 + 6 * ((k * 7) % 5)}%"></i>' for k in range(72))
        return (f'<div class="wave empty"><div class="bars">{bars}</div>'
                f'<div class="wave-meta"><span>00:00</span><em>Add audio to see its waveform</em>'
                f'<span>--:--</span></div></div>')
    bars = "".join(f'<i style="height:{max(6, int(p * 100))}%;animation-delay:{k * 12}ms"></i>'
                   for k, p in enumerate(info["peaks"]))
    return (f'<div class="wave"><div class="bars">{bars}</div>'
            f'<div class="wave-meta"><span>00:00</span><em>{escape(info["name"])}</em>'
            f'<span>{fmt_time(info["duration"])}</span></div></div>')


def transcript_card(state, text="", duration=None, language="English", model_label="Own model",
                    message=""):
    """Center output panel. state: empty | loading | done | nospeech | notready | error.
    'done' shows the model's real output text; there is no placeholder text."""
    if state == "loading":
        return """
<div class="tcard loading">
  <div class="thead"><span class="ts">00:00</span><span class="who">Transcribing</span>
    <span class="eq"><i></i><i></i><i></i><i></i><i></i></span></div>
  <div class="skel"><i></i><i></i><i style="width:62%"></i></div>
</div>"""
    if state == "error":
        return (f'<div class="tcard error"><div class="thead"><span class="ts">!</span>'
                f'<span class="who">Couldn\'t transcribe</span></div>'
                f'<p>{escape(message)}</p></div>')
    if state == "notready":
        return (f'<div class="tcard done"><div class="thead"><span class="ts">--:--</span>'
                f'<span class="who">Model not trained yet</span><span class="chips">'
                f'<span class="chip c-amber">Not available</span></span></div>'
                f'<div class="notice">{icon("cpu", 20)}<div><b>No transcription yet - the model '
                f'has not been trained.</b><span>{escape(message)}</span></div></div></div>')
    if state == "nospeech":
        span = f"00:00 – {fmt_time(duration)}" if duration else "00:00"
        return (f'<div class="tcard done"><div class="thead"><span class="ts">{span}</span>'
                f'<span class="who">Transcript</span><span class="chips">'
                f'<span class="chip c-blue">{escape(language)}</span></span></div>'
                f'<p class="ttext muted-text">No speech was recognized in this audio.</p></div>')
    if state == "empty" or not text:
        msg = message or "Your transcript will appear here."
        return (f'<div class="tcard empty"><div class="empty-ico">{icon("sparkles", 26)}</div>'
                f'<p>{escape(msg)}</p><small>Upload or record audio, then press '
                f'<b>Transcribe</b>.</small></div>')
    chips = [f'<span class="chip c-blue">{escape(language)}</span>',
             f'<span class="chip c-green">{escape(model_label)}</span>']
    span = f"00:00 – {fmt_time(duration)}" if duration else "00:00"
    body = f'<p class="ttext">{escape(text)}</p>'
    return f"""
<div class="tcard done">
  <div class="thead"><span class="ts">{span}</span><span class="who">Transcript</span>
    <span class="chips">{''.join(chips)}</span></div>
  {body}
</div>"""


def stats_panel(stats=None, duration=None, seconds=None):
    def cell(icon_name, label, value):
        return (f'<div class="stat"><div class="tile sm">{icon(icon_name, 16)}</div>'
                f'<div><small>{label}</small><b>{value}</b></div></div>')
    s = stats or {}
    return ('<div class="stats">'
            + cell("words", "Words", s.get("words", "—"))
            + cell("format", "Characters", s.get("chars", "—"))
            + cell("clock", "Audio", fmt_time(duration) if duration else "—")
            + cell("timer", "Processed in", f"{seconds:.2f} s" if seconds is not None else "—")
            + "</div>")


def status_line(text, kind="info"):
    return f'<div class="status-line {kind}">{escape(text)}</div>' if text else ""


def how_it_works():
    steps = [("upload", "Add audio", "Drag & drop a WAV, FLAC or MP3 file, or record with your microphone."),
             ("wave", "Clean 16 kHz signal", "Audio is decoded, mixed to mono, resampled and turned into 80-band log-Mel features."),
             ("cpu", "Our own network", "A CNN + 5-layer BiGRU predicts characters; CTC decoding turns them into words."),
             ("words", "Copy or download", "Copy the transcript to the clipboard or save it as a .txt file.")]
    cards = "".join(f'<div class="step"><div class="tile">{icon(i)}</div><span>0{n}</span>'
                    f'<h4>{escape(t)}</h4><p>{escape(d)}</p></div>'
                    for n, (i, t, d) in enumerate(steps, 1))
    return f'<section class="section" id="how"><h2>How it works</h2><div class="steps">{cards}</div></section>'


def about():
    return f"""
<section class="section about" id="about">
  <div><h2>About the model</h2>
    <p>A compact speech recognizer designed and trained in this project: convolutional
       front-end with 4× time reduction, five bidirectional GRU layers and a 29-character
       CTC output. Weights start from random initialization and are trained on LibriSpeech
       train-clean-100.</p></div>
  <div class="about-chips">
    <span class="chip c-purple">CNN + BiGRU + CTC</span><span class="chip c-blue">3.37 M params</span>
    <span class="chip c-green">Random init</span><span class="chip c-pink">LibriSpeech</span>
  </div>
</section>
<footer class="foot">SpeechToText · speech recognition built from scratch</footer>"""
