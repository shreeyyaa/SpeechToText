"""SpeechToText web app (Gradio).

    .\\.venv\\Scripts\\python.exe app\\app.py
    -> open http://127.0.0.1:7860

Transcripts come only from our own trained CNN + BiGRU + CTC model. The app loads
checkpoints/best_model.pt (or --checkpoint / STT_CHECKPOINT) automatically - also
when the file is added or replaced while the app is running. Until it exists the
UI shows "Model not trained yet" and produces no text (no placeholder, no API).

Modules:  backend.py (model loading, inference, audio)  components.py (HTML)
          theme.py (theme, JS)  static/style.css (design)  app.py (layout + events)
"""

import argparse
import re
import sys
from pathlib import Path

import gradio as gr

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import components as ui  # noqa: E402
from backend import (DEFAULT_CHECKPOINT, LANGUAGES, MAX_SECONDS,  # noqa: E402,F401
                     NOT_READY_PREFIX, FixedModel, ModelNotReady, ModelRegistry,
                     ModelTranscriber, audio_details, make_transcriber, process_audio,
                     text_stats, write_txt)
from theme import COPY_JS, CSS, HEAD_JS, THEME  # noqa: E402,F401

LANG_NAMES = dict((code, name) for name, code in LANGUAGES)


def _status_kind(status):
    return "ok" if status.startswith("✅") else "err" if status.startswith("❌") else "warn"


def _plain(status):
    """Markdown status -> plain text for the status line."""
    return re.sub(r"[*`]", "", status).lstrip("✅⚠️❌ ").strip()


def build_ui(models):
    """models: a ModelRegistry (normal use) or a single transcriber (tests)."""
    if not hasattr(models, "get"):
        models = FixedModel(models)
    current = models.get()

    with gr.Blocks(title="SpeechToText - Turn Your Voice Into Text") as demo:
        header = gr.HTML(ui.header(current))
        gr.HTML(ui.hero())

        with gr.Column(elem_id="studio"):
            gr.HTML('<div class="window-bar"><div class="left"><span class="dots"><i></i><i></i><i></i></span>'
                    'Transcription Studio<span class="tag">New session</span></div>'
                    f'<div class="right">English · 16 kHz · up to {MAX_SECONDS:.0f} s per clip</div></div>')

            with gr.Row(elem_id="cols", equal_height=False):
                # ---- left: file information + language -------------------
                with gr.Column(scale=3, min_width=250, elem_id="side-left"):
                    details = gr.HTML(ui.details_panel(None))
                    gr.HTML('<div class="divider"></div>')
                    lang = gr.Dropdown(choices=LANGUAGES, value="en", label="Language",
                                       info="English for now - more languages later",
                                       interactive=True, elem_id="lang")
                    model_card = gr.HTML(ui.model_card(current))

                # ---- center: input, waveform, transcript -----------------
                with gr.Column(scale=7, min_width=320, elem_id="main-col"):
                    mode = gr.State("upload")
                    with gr.Tabs(elem_id="input-tabs") as tabs:
                        with gr.Tab("Upload file", id="upload") as tab_up:
                            upload = gr.Audio(sources=["upload"], type="filepath",
                                              label="Drop WAV, FLAC or MP3 here",
                                              elem_id="upload-audio",
                                              waveform_options=gr.WaveformOptions(
                                                  waveform_color="#6d5bd0",
                                                  waveform_progress_color="#22d3ee"))
                        with gr.Tab("Record", id="record") as tab_rec:
                            mic = gr.Audio(sources=["microphone"], type="filepath",
                                           label="Record from your microphone",
                                           elem_id="mic-audio",
                                           waveform_options=gr.WaveformOptions(
                                               waveform_color="#6d5bd0",
                                               waveform_progress_color="#22d3ee",
                                               show_recording_waveform=True))
                    wave = gr.HTML(ui.waveform(None))
                    run_btn = gr.Button("Transcribe", elem_id="transcribe-btn")
                    card = gr.HTML(ui.transcript_card("empty"))

                # ---- right: actions + stats -------------------------------
                with gr.Column(scale=3, min_width=250, elem_id="side-right"):
                    gr.HTML(ui.panel_title("Actions"))
                    copy_btn = gr.Button("📋  Copy text", elem_id="copy-btn", elem_classes="action-btn")
                    dl_btn = gr.DownloadButton("⬇️  Download TXT", value=None, interactive=False,
                                               elem_id="download-btn", elem_classes="action-btn")
                    clear_btn = gr.Button("🗑️  Clear", elem_id="clear-btn", elem_classes="action-btn")
                    gr.HTML('<div class="divider"></div>' + ui.panel_title("Insights"))
                    stats = gr.HTML(ui.stats_panel())
                    status_html = gr.HTML("")

        gr.HTML(ui.how_it_works())
        gr.HTML(ui.about())

        # hidden values: transcript text and raw status (also the /transcribe API outputs)
        text = gr.Textbox(visible=False)
        status = gr.Textbox(visible=False)

        # ---------------- events -------------------------------------------
        # New audio or another input tab -> fresh details/waveform, old result cleared.
        audio_outputs = [details, wave, card, stats, dl_btn, status_html, text, status]

        def show_audio(path):
            info = audio_details(path)
            return (ui.details_panel(info), ui.waveform(info), ui.transcript_card("empty"),
                    ui.stats_panel(), gr.DownloadButton(value=None, interactive=False), "", "", "")

        def select_tab(name, path):
            return (name, *show_audio(path))

        tab_up.select(lambda p: select_tab("upload", p), inputs=upload,
                      outputs=[mode, *audio_outputs], api_visibility="private")
        tab_rec.select(lambda p: select_tab("record", p), inputs=mic,
                       outputs=[mode, *audio_outputs], api_visibility="private")
        upload.change(show_audio, inputs=upload, outputs=audio_outputs, api_visibility="private")
        mic.change(show_audio, inputs=mic, outputs=audio_outputs, api_visibility="private")

        def start():
            return (gr.Button("Transcribing…", interactive=False, elem_classes=["busy"]),
                    ui.transcript_card("loading"), "")

        def run(upload_path, mic_path=None, active="upload"):
            """Real inference with our own model (checkpoint looked up per request)."""
            path = mic_path if active == "record" else upload_path
            return process_audio(path, models.get())

        def model_status():
            m = models.get()
            return ui.header(m), ui.model_card(m)

        def finish(txt, st, lang_code, upload_path, mic_path, active):
            path = mic_path if active == "record" else upload_path
            info = audio_details(path) if path else None
            dur = info.get("duration") if info and "error" not in info else None
            secs = re.search(r"processed in ([\d.]+) s", st)
            btn = gr.Button("Transcribe", interactive=True, elem_classes=[])
            lang_name = LANG_NAMES.get(lang_code, "English")
            no_file = gr.DownloadButton(value=None, interactive=False)
            if st.startswith(NOT_READY_PREFIX):
                reason = st[len(NOT_READY_PREFIX):].lstrip(". ")
                return (ui.transcript_card("notready", message=reason), ui.stats_panel(), no_file,
                        btn, ui.status_line("Model not trained yet - no transcription produced.",
                                            "warn"))
            if not txt and st.startswith("✅"):          # model ran, recognized nothing
                return (ui.transcript_card("nospeech", duration=dur, language=lang_name),
                        ui.stats_panel({"words": 0, "chars": 0}, dur,
                                       float(secs.group(1)) if secs else None),
                        no_file, btn, ui.status_line(_plain(st), "warn"))
            if not txt:
                kind = _status_kind(st) if st else "warn"
                state = "error" if kind == "err" or (info and "error" in info) else "empty"
                return (ui.transcript_card(state, message=_plain(st)), ui.stats_panel(),
                        no_file, btn, ui.status_line(_plain(st), kind))
            return (ui.transcript_card("done", txt, dur, lang_name, "Own model"),
                    ui.stats_panel(text_stats(txt), dur, float(secs.group(1)) if secs else None),
                    gr.DownloadButton(value=write_txt(txt, Path(path).name if path else None),
                                      interactive=True),
                    btn, ui.status_line(_plain(st), "ok"))

        (run_btn.click(start, outputs=[run_btn, card, status_html], api_visibility="private")
            .then(run, inputs=[upload, mic, mode], outputs=[text, status], api_name="transcribe")
            .then(finish, inputs=[text, status, lang, upload, mic, mode],
                  outputs=[card, stats, dl_btn, run_btn, status_html], api_visibility="private")
            .then(model_status, outputs=[header, model_card], api_visibility="private"))

        # Page (re)load shows the current model state (checkpoint may have been added).
        demo.load(model_status, outputs=[header, model_card], api_visibility="private")

        copy_btn.click(None, inputs=text, js=COPY_JS)

        def clear():
            return (None, None, "", "", ui.details_panel(None), ui.waveform(None),
                    ui.transcript_card("empty"), ui.stats_panel(),
                    gr.DownloadButton(value=None, interactive=False), "")

        clear_btn.click(clear, outputs=[upload, mic, text, status, details, wave, card, stats,
                                        dl_btn, status_html], api_visibility="private")
    return demo


def main():
    ap = argparse.ArgumentParser(description="SpeechToText web UI")
    ap.add_argument("--checkpoint", help=f"trained best_model.pt (default: {DEFAULT_CHECKPOINT})")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public Gradio link (off by default)")
    args = ap.parse_args()
    if args.checkpoint and not Path(args.checkpoint).is_file():
        sys.exit(f"checkpoint not found: {args.checkpoint}")
    models = ModelRegistry(args.checkpoint, args.device)
    m = models.get()
    print(f"Model: {m.name} - {m.details}")
    build_ui(models).launch(server_name=args.host, server_port=args.port, share=args.share,
                                 theme=THEME, css=CSS, js=HEAD_JS, footer_links=[])


if __name__ == "__main__":
    main()
