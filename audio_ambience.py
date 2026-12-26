import base64
import json
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components

GITHUB_LOFI_TRACKS = {
    "2 AM Debug Loop": "https://github.com/aenn9114/lofi/raw/refs/heads/main/2-am-debug-loop.mp3",
    "After School Rain": "https://github.com/aenn9114/lofi/raw/refs/heads/main/after-school-rain.mp3",
    "Bamboo Shadow Waltz": "https://github.com/aenn9114/lofi/raw/refs/heads/main/bamboo-shadow-waltz.mp3",
    "Brushstrokes and Rain": "https://github.com/aenn9114/lofi/raw/refs/heads/main/brushstrokes-and-rain.mp3",
    "Drifting Through Fog": "https://github.com/aenn9114/lofi/raw/refs/heads/main/drifting-through-fog.mp3",
    "Dust on the Morning Keys": "https://github.com/aenn9114/lofi/raw/refs/heads/main/dust-on-the-morning-keys.mp3",
}


def _resolve_audio_src(src: str) -> str:
    bersih = (src or "").strip()
    if not bersih:
        return ""
    if bersih.startswith(("http://", "https://", "data:")):
        return bersih.replace('"', "&quot;").replace("<", "")
    p = Path(bersih)
    if not p.exists() or not p.is_file():
        return ""
    mime = {
        ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg",
        ".wav": "audio/wav",
    }.get(p.suffix.lower(), "audio/mpeg")
    encoded = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def render_lofi_and_keyboard_audio(
    lofi_src: str = "",
    tracks: dict[str, str] | None = None,
    lofi_volume: float = 0.70,
    key_volume: float = 0.55,
    music_enabled_default: bool = False,
    keys_enabled_default: bool = True,
    default_track: str = "2 AM Debug Loop",
    default_switch: str = "Tactile",
    height: int = 258,
    in_sidebar: bool = True,
    accent_color: str = "#159A98",
    is_dark: bool = True,
) -> None:
    """
    Pemutar lagu lo-fi dari repositori GitHub aenn9114/lofi dengan kontrol
    Start/Stop Lagu dan Start/Stop Mechanical Keyboard yang independen.
    """
    switch_key = default_switch if default_switch in ("Linear", "Tactile", "Clicky") else "Tactile"

    raw_tracks = tracks if tracks else GITHUB_LOFI_TRACKS
    resolved_tracks: dict[str, str] = {}
    for title, url in raw_tracks.items():
        resolved_tracks[title] = _resolve_audio_src(url)

    if lofi_src and (lofi_src or "").strip():
        resolved_tracks["Custom Source"] = _resolve_audio_src(lofi_src)

    track_names = list(resolved_tracks.keys()) or ["Lo-Fi"]
    track_key = default_track if default_track in resolved_tracks else track_names[0]
    initial_src = resolved_tracks.get(track_key, "")

    lofi_pct = int(round(max(0.0, min(1.0, float(lofi_volume))) * 100))
    key_pct = int(round(max(0.0, min(1.0, float(key_volume))) * 100))
    tracks_json = json.dumps(resolved_tracks)

    panel_bg = "rgba(255,255,255,0.03)" if is_dark else "rgba(18,41,62,0.025)"
    panel_border = "rgba(255,255,255,0.14)" if is_dark else "rgba(18,41,62,0.14)"
    text_color = "#E6EFF6" if is_dark else "#1F3344"
    muted_color = "#9BB0C1" if is_dark else "#5E7385"
    select_bg = "#172431" if is_dark else "#FFFFFF"
    select_border = "rgba(255,255,255,0.18)" if is_dark else "rgba(18,41,62,0.20)"
    chip_bg = "rgba(255,255,255,0.07)" if is_dark else "rgba(18,41,62,0.06)"

    track_options_html = "".join(
        f'<option value="{name.replace(chr(34), "&quot;")}"{" selected" if name == track_key else ""}>{name}</option>'
        for name in track_names
    )
    switch_options_html = "".join(
        f'<option value="{name}"{" selected" if name == switch_key else ""}>{name}</option>'
        for name in ("Linear", "Tactile", "Clicky")
    )

    music_btn_label = "⏸ Pause Lagu" if music_enabled_default else "▶ Play Lagu"
    keys_btn_label = "⌨ Keys: ON" if keys_enabled_default else "⌨ Keys: OFF"

    html = f"""
    <div id="ambience-bar" style="
      box-sizing:border-box;width:100%;max-width:100%;overflow:hidden;
      display:flex;flex-direction:column;gap:8px;
      font-family:'Inter','Segoe UI',system-ui,-apple-system,sans-serif;font-size:12.5px;
      padding:12px;border-radius:12px;
      border:1px solid {panel_border};background:{panel_bg};color:{text_color};
    ">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;flex-wrap:wrap;">
        <span style="font-family:'Plus Jakarta Sans','Inter',sans-serif;font-weight:700;font-size:12px;letter-spacing:.02em;">
          Lo-Fi Music &amp; Switch
        </span>
        <span id="audio-status" style="color:{muted_color};font-size:11px;font-variant-numeric:tabular-nums;">
          Lagu Off · Keys {"On" if keys_enabled_default else "Off"}
        </span>
      </div>

      <select id="track-select" aria-label="Pilih track lo-fi" style="
        width:100%;min-width:0;padding:7px 8px;border-radius:8px;
        border:1px solid {select_border};background:{select_bg};color:{text_color};
        font-weight:500;font-size:12px;font-family:'Inter',sans-serif;
      ">
        {track_options_html}
      </select>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;">
        <button id="btn-music" type="button" style="
          cursor:pointer;padding:7px 10px;border-radius:8px;border:none;
          background:{accent_color};color:#FFFFFF;font-weight:600;font-size:11.5px;
          font-family:'Inter',sans-serif;white-space:nowrap;
        ">{music_btn_label}</button>

        <button id="btn-keys" type="button" style="
          cursor:pointer;padding:7px 10px;border-radius:8px;
          border:1px solid {accent_color if keys_enabled_default else select_border};
          background:{chip_bg};color:{text_color};font-weight:600;font-size:11.5px;
          font-family:'Inter',sans-serif;white-space:nowrap;
        ">{keys_btn_label}</button>
      </div>

      <div style="display:grid;grid-template-columns:1fr auto;gap:7px;align-items:center;">
        <select id="switch-select" aria-label="Profil mechanical switch" style="
          width:100%;min-width:0;padding:6px 8px;border-radius:8px;
          border:1px solid {select_border};background:{select_bg};color:{text_color};
          font-weight:500;font-size:12px;font-family:'Inter',sans-serif;
        ">
          {switch_options_html}
        </select>

        <button id="btn-test-key" type="button" style="
          cursor:pointer;padding:6px 10px;border-radius:8px;
          border:1px solid {select_border};background:{chip_bg};color:{text_color};
          font-weight:500;font-size:11.5px;font-family:'Inter',sans-serif;white-space:nowrap;
        ">Test</button>
      </div>

      <div style="display:flex;flex-direction:column;gap:6px;">
        <label style="display:grid;grid-template-columns:46px 1fr 38px;align-items:center;gap:6px;font-size:12px;">
          <span style="color:{muted_color};">Lagu</span>
          <input id="vol-lofi" type="range" min="0" max="100" step="1" value="{lofi_pct}" style="width:100%;min-width:0;accent-color:{accent_color};cursor:pointer;">
          <span id="vol-lofi-val" style="text-align:right;font-variant-numeric:tabular-nums;">{lofi_pct}%</span>
        </label>

        <label style="display:grid;grid-template-columns:46px 1fr 38px;align-items:center;gap:6px;font-size:12px;">
          <span style="color:{muted_color};">Keys</span>
          <input id="vol-keys" type="range" min="0" max="100" step="1" value="{key_pct}" style="width:100%;min-width:0;accent-color:{accent_color};cursor:pointer;">
          <span id="vol-keys-val" style="text-align:right;font-variant-numeric:tabular-nums;">{key_pct}%</span>
        </label>
      </div>

      <audio id="lofi-player" loop preload="metadata" src="{initial_src}"></audio>
    </div>

    <script>
    (function() {{
      const TRACKS = {tracks_json};
      const trackSelect = document.getElementById("track-select");
      const btnMusic = document.getElementById("btn-music");
      const btnKeys = document.getElementById("btn-keys");
      const btnTestKey = document.getElementById("btn-test-key");
      const switchSelect = document.getElementById("switch-select");
      const statusEl = document.getElementById("audio-status");
      const lofiEl = document.getElementById("lofi-player");
      const volLofi = document.getElementById("vol-lofi");
      const volKeys = document.getElementById("vol-keys");
      const volLofiVal = document.getElementById("vol-lofi-val");
      const volKeysVal = document.getElementById("vol-keys-val");

      let musicPlaying = {"true" if music_enabled_default else "false"};
      let keysEnabled = {"true" if keys_enabled_default else "false"};
      let streamError = false;
      let audioCtx = null;
      let keysGain = null;
      let lastKeyTime = 0;

      const accentColor = "{accent_color}";
      const inactiveBorder = "{select_border}";

      function getMusicGain() {{
        return Math.max(0, Math.min(1, parseFloat(volLofi.value || "0") / 100));
      }}

      function getKeysGain() {{
        return Math.max(0, Math.min(1, parseFloat(volKeys.value || "0") / 100));
      }}

      function ensureKeyCtx() {{
        if (!audioCtx) {{
          const Ctx = window.AudioContext || window.webkitAudioContext;
          if (!Ctx) return;
          audioCtx = new Ctx();
          keysGain = audioCtx.createGain();
          keysGain.gain.value = getKeysGain() * 0.9;
          keysGain.connect(audioCtx.destination);
        }}
        if (audioCtx && audioCtx.state === "suspended") {{
          audioCtx.resume().catch(() => {{}});
        }}
      }}

      function updateUI() {{
        const mPct = Math.round(getMusicGain() * 100);
        const kPct = Math.round(getKeysGain() * 100);
        volLofiVal.textContent = mPct + "%";
        volKeysVal.textContent = kPct + "%";

        btnMusic.textContent = musicPlaying ? "⏸ Pause Lagu" : "▶ Play Lagu";
        btnKeys.textContent = keysEnabled ? "⌨ Keys: ON" : "⌨ Keys: OFF";
        btnKeys.style.borderColor = keysEnabled ? accentColor : inactiveBorder;

        const mLabel = musicPlaying ? (streamError ? "Lagu Err" : "Lagu On") : "Lagu Off";
        const kLabel = keysEnabled ? "Keys On" : "Keys Off";
        statusEl.textContent = mLabel + " (" + mPct + "%) · " + kLabel + " (" + kPct + "%)";
      }}

      function syncVolumes() {{
        lofiEl.volume = getMusicGain();
        if (keysGain && audioCtx) {{
          keysGain.gain.setTargetAtTime(getKeysGain() * 0.9, audioCtx.currentTime, 0.02);
        }}
        updateUI();
      }}

      function playCurrentTrack() {{
        const title = trackSelect.value;
        const url = (TRACKS[title] || "").trim();
        streamError = false;
        if (!url) {{
          streamError = true;
          musicPlaying = false;
          lofiEl.pause();
          updateUI();
          return;
        }}
        if (lofiEl.getAttribute("src") !== url) {{
          lofiEl.src = url;
        }}
        lofiEl.muted = false;
        lofiEl.volume = getMusicGain();
        lofiEl.play().then(() => {{
          musicPlaying = true;
          updateUI();
        }}).catch(() => {{
          streamError = true;
          musicPlaying = false;
          updateUI();
        }});
      }}

      function toggleMusic() {{
        if (musicPlaying) {{
          musicPlaying = false;
          lofiEl.pause();
          updateUI();
        }} else {{
          musicPlaying = true;
          playCurrentTrack();
        }}
      }}

      function toggleKeys() {{
        keysEnabled = !keysEnabled;
        if (keysEnabled) {{
          ensureKeyCtx();
        }}
        syncVolumes();
      }}

      function playMechanicalKey(isSpecial, forcePreview) {{
        if (!forcePreview && !keysEnabled) return;
        ensureKeyCtx();
        syncVolumes();
        if (!audioCtx || !keysGain) return;

        const nowMs = performance.now();
        if (!forcePreview && nowMs - lastKeyTime < 45) return;
        lastKeyTime = nowMs;

        const profile = switchSelect.value || "Tactile";
        const t = audioCtx.currentTime;
        const jitter = (Math.random() - 0.5) * 28;
        const mult = isSpecial ? 1.25 : 1.0;

        const bodyOsc = audioCtx.createOscillator();
        const bodyGain = audioCtx.createGain();
        bodyOsc.type = profile === "Linear" ? "sine" : "triangle";
        const baseFreq = (isSpecial ? 140 : 215) + jitter;
        bodyOsc.frequency.setValueAtTime(baseFreq, t);
        bodyOsc.frequency.exponentialRampToValueAtTime(58, t + 0.048);

        bodyGain.gain.setValueAtTime(0.45 * mult, t);
        bodyGain.gain.exponentialRampToValueAtTime(0.001, t + 0.055);
        bodyOsc.connect(bodyGain);
        bodyGain.connect(keysGain);
        bodyOsc.start(t);
        bodyOsc.stop(t + 0.06);

        const len = Math.max(1, Math.floor(audioCtx.sampleRate * (profile === "Clicky" ? 0.026 : 0.015)));
        const buf = audioCtx.createBuffer(1, len, audioCtx.sampleRate);
        const data = buf.getChannelData(0);
        for (let i = 0; i < len; i++) {{
          data[i] = (Math.random() * 2 - 1) * Math.exp(-i / (len * 0.32));
        }}
        const noise = audioCtx.createBufferSource();
        noise.buffer = buf;

        const filter = audioCtx.createBiquadFilter();
        filter.type = "bandpass";
        filter.frequency.setValueAtTime(
          profile === "Clicky" ? 3900 : (profile === "Tactile" ? 2650 : 1450),
          t
        );
        filter.Q.setValueAtTime(profile === "Clicky" ? 2.4 : 1.3, t);

        const nGain = audioCtx.createGain();
        const clickLevel = profile === "Clicky" ? 0.72 : (profile === "Tactile" ? 0.42 : 0.16);
        nGain.gain.setValueAtTime(clickLevel * mult, t);
        nGain.gain.exponentialRampToValueAtTime(0.001, t + (profile === "Clicky" ? 0.028 : 0.018));

        noise.connect(filter);
        filter.connect(nGain);
        nGain.connect(keysGain);
        noise.start(t);
      }}

      lofiEl.addEventListener("error", () => {{
        streamError = true;
        musicPlaying = false;
        updateUI();
      }});

      btnMusic.addEventListener("click", toggleMusic);
      btnKeys.addEventListener("click", toggleKeys);
      btnTestKey.addEventListener("click", () => playMechanicalKey(false, true));
      trackSelect.addEventListener("change", () => {{
        if (musicPlaying) {{
          playCurrentTrack();
        }}
      }});
      switchSelect.addEventListener("change", () => playMechanicalKey(false, true));
      volLofi.addEventListener("input", syncVolumes);
      volKeys.addEventListener("input", syncVolumes);

      function onKeyDown(e) {{
        if (!keysEnabled || e.repeat) return;
        const isSpecial = e.code === "Space" || e.code === "Enter" || e.code === "Backspace";
        playMechanicalKey(isSpecial, false);
      }}

      const targets = [document];
      try {{
        if (window.parent && window.parent.document && window.parent.document !== document) {{
          targets.push(window.parent.document);
        }}
      }} catch (_) {{}}

      targets.forEach((doc) => doc.addEventListener("keydown", onKeyDown, {{ passive: true }}));
      window.addEventListener("beforeunload", () => {{
        targets.forEach((doc) => doc.removeEventListener("keydown", onKeyDown));
        lofiEl.pause();
      }});

      syncVolumes();
    }})();
    </script>
    """
    if in_sidebar:
        with st.sidebar:
            components.html(html, height=height, scrolling=False)
    else:
        components.html(html, height=height, scrolling=False)