/* Injected via Playwright add_init_script before app scripts run.
 * Forces /ws/audio, replaces only hardware mic capture with causal 100 ms PCM16 replay,
 * and wraps the real window.createTranslatorUI to verify DOM writes + rAF paint times.
 */
(() => {
  "use strict";
  Object.defineProperty(window, "SpeechRecognition", { configurable: true, value: undefined });
  Object.defineProperty(window, "webkitSpeechRecognition", { configurable: true, value: undefined });

  const state = {
    pcm: null, frameBytes: 3200, bps: 32000,
    connectingAt: null, connectMs: null, audioT0: null, audioBytes: 0, maxDriftMs: 0,
    captions: [], errors: [], ended: false, closeCode: null,
    rafs: [], port: null, stopped: false, resolve: null, startedAt: null, fatal: null,
  };

  const NativeWS = window.WebSocket;
  window.WebSocket = class extends NativeWS {
    constructor(url, protocols) {
      super(url, protocols);
      this.addEventListener("message", (ev) => {
        if (typeof ev.data === "string" && ev.data.includes('"ended"')) {
          try { if (JSON.parse(ev.data).type === "ended") state.ended = true; } catch (_) {}
        }
      });
      this.addEventListener("close", (ev) => { state.closeCode = ev.code ?? null; });
    }
  };

  const track = { stop() {} };
  const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
  Object.defineProperty(navigator, "mediaDevices", {
    configurable: true,
    value: { getUserMedia: async () => stream },
  });

  const noopNode = () => ({ connect() {}, disconnect() {} });
  class ReplayAudioContext {
    constructor() {
      this.state = "running";
      this.audioWorklet = { addModule: async () => {} };
      this.destination = {};
    }
    async resume() { this.state = "running"; }
    async close() { this.state = "closed"; }
    createMediaStreamSource() { return noopNode(); }
    createGain() { return { ...noopNode(), gain: { value: 0 } }; }
  }
  class ReplayWorkletNode {
    constructor() {
      const port = {
        onmessage: null,
        postMessage(msg) {
          if (msg && msg.type === "flush") {
            state.stopped = true;
            setTimeout(() => port.onmessage?.({ data: { type: "flushed" } }), 0);
          }
        },
        close() { state.stopped = true; port.onmessage = null; },
      };
      this.port = state.port = port;
    }
    connect() {}
    disconnect() { state.stopped = true; }
  }
  window.AudioContext = window.webkitAudioContext = ReplayAudioContext;
  window.AudioWorkletNode = ReplayWorkletNode;

  function hasVisibleColor(value) {
    if (!value || value === "transparent") return false;
    const slash = value.match(/\/\s*([\d.]+)%?\s*\)$/);
    if (slash) return parseFloat(slash[1]) > 0;
    const legacy = value.match(/^(?:rgba|hsla)\([^,]+,[^,]+,[^,]+,\s*([\d.]+)%?\s*\)$/i);
    if (legacy) return parseFloat(legacy[1]) > 0;
    return true;
  }

  function visibleText(node, text) {
    if (!node || !node.isConnected || typeof text !== "string" || !text.trim() ||
        node.textContent !== text ||
        !node.checkVisibility({contentVisibilityAuto: true, opacityProperty: true, visibilityProperty: true})) {
      return false;
    }
    const nodeStyle = getComputedStyle(node);
    if (parseFloat(nodeStyle.fontSize) <= 0 || !hasVisibleColor(nodeStyle.color)) return false;
    if (nodeStyle.webkitTextFillColor && !hasVisibleColor(nodeStyle.webkitTextFillColor)) return false;
    const nodeRect = node.getBoundingClientRect();
    if (nodeRect.width <= 0 || nodeRect.height <= 0) return false;

    // Text rectangles reflect line wrapping. Intersect the viewport with each
    // scroll or clipping ancestor so captions outside the history or viewport are excluded.
    const vv = window.visualViewport;
    let left = 0, top = 0;
    let right = vv ? Math.min(document.documentElement.clientWidth, vv.width) : document.documentElement.clientWidth;
    let bottom = vv ? Math.min(document.documentElement.clientHeight, vv.height) : document.documentElement.clientHeight;
    for (let parent = node; parent && parent !== document.documentElement; parent = parent.parentElement) {
      const style = getComputedStyle(parent);
      if (style.display === "inline") continue;
      if (style.overflowX === "visible" && style.overflowY === "visible") continue;
      const rect = parent.getBoundingClientRect();
      if (style.overflowX !== "visible") {
        left = Math.max(left, rect.left + parent.clientLeft);
        right = Math.min(right, rect.left + parent.clientLeft + parent.clientWidth);
      }
      if (style.overflowY !== "visible") {
        top = Math.max(top, rect.top + parent.clientTop);
        bottom = Math.min(bottom, rect.top + parent.clientTop + parent.clientHeight);
      }
    }
    if (right <= left || bottom <= top) return false;

    // With pre-wrap, Chromium can put a trailing space in its own rectangle
    // past the scroll edge. Only the painted words need to fit and be visible.
    const content = node.firstChild;
    if (content?.nodeType !== Node.TEXT_NODE || content !== node.lastChild) return false;
    const range = document.createRange();
    function visibleRect(r) {
      if (r.left < left - 1 || r.top < top - 1 || r.right > right + 1 || r.bottom > bottom + 1) {
        return false;
      }
      const cy = Math.min(bottom - 0.5, Math.max(top + 0.5, (r.top + r.bottom) / 2));
      const dx = Math.min(4, r.width / 4);
      const xs = [
        Math.min(right - 0.5, Math.max(left + 0.5, r.left + dx)),
        Math.min(right - 0.5, Math.max(left + 0.5, (r.left + r.right) / 2)),
        Math.min(right - 0.5, Math.max(left + 0.5, r.right - dx)),
      ];
      return xs.every(x => {
        const hit = document.elementFromPoint(x, cy);
        return !!hit && node.contains(hit);
      });
    }
    for (const word of text.matchAll(/\S+/gu)) {
      range.setStart(content, word.index);
      range.setEnd(content, word.index + word[0].length);
      const rects = Array.from(range.getClientRects()).filter(r => r.width > 0 && r.height > 0);
      if (!rects.length || !rects.every(visibleRect)) return false;
    }
    return true;
  }

  function recordPaint(kind, en, ru, wsMs, stillVisible) {
    state.rafs.push(new Promise((done) => {
      // Validate visibility at the first frame (just before frame 1 paints), then
      // record the timestamp in the nested rAF as a conservative upper bound so a
      // caption visibly painted on frame 1 is not disqualified if replaced next frame.
      window.requestAnimationFrame(() => {
        const visibleAtFirstFrame = stillVisible();
        window.requestAnimationFrame(() => {
          const dispMs = state.audioT0 === null ? 0 : performance.now() - state.audioT0;
          state.captions.push({
            kind, en, ru, ws_ms: wsMs, displayed_ms: dispMs,
            raf_ms: Math.max(0, dispMs - wsMs), dom_ok: visibleAtFirstFrame,
          });
          done();
        });
      });
    }));
  }

  async function pumpAudio() {
    const bytes = state.pcm;
    const port = state.port;
    if (!bytes || !port) return;
    state.audioT0 = performance.now();
    state.stopped = false;
    for (let off = 0; off < bytes.length && !state.stopped; ) {
      if (typeof port.onmessage !== "function") break;
      const end = Math.min(off + state.frameBytes, bytes.length);
      const target = state.audioT0 + (end / state.bps) * 1000;
      while (!state.stopped) {
        const wait = target - performance.now();
        if (wait <= 0.5) break;
        await new Promise((r) => setTimeout(r, Math.max(1, Math.floor(wait))));
      }
      if (state.stopped || typeof port.onmessage !== "function") break;
      state.maxDriftMs = Math.max(state.maxDriftMs, Math.abs(performance.now() - target));
      const chunk = bytes.slice(off, end);
      state.audioBytes += chunk.byteLength;
      port.onmessage({ data: chunk.buffer });
      off = end;
    }
    if (!state.stopped) {
      const btn = document.getElementById("toggle");
      if (btn && btn.dataset.active === "true" && !btn.disabled) btn.click();
    }
  }

  function finish() {
    if (!state.resolve) return;
    const done = state.resolve;
    state.resolve = null;
    void Promise.all(state.rafs).then(() => done({
      connect_ms: state.connectMs, audio_bytes: state.audioBytes,
      wall_ms: state.startedAt === null ? 0 : performance.now() - state.startedAt,
      captions: state.captions, errors: state.errors, ended: state.ended,
      close_code: state.closeCode, fatal: state.fatal, max_drift_ms: state.maxDriftMs,
    }));
  }

  let wrappedFactory = null;
  Object.defineProperty(window, "createTranslatorUI", {
    configurable: true, enumerable: true,
    get: () => wrappedFactory,
    set(orig) {
      wrappedFactory = typeof orig !== "function" ? orig : (...args) => {
        const ui = orig(...args);
        return {
          ...ui,
          connecting() { state.connectingAt = performance.now(); return ui.connecting(); },
          connected() {
            if (state.connectingAt !== null) state.connectMs = Math.max(0, performance.now() - state.connectingAt);
            const r = ui.connected();
            void pumpAudio();
            return r;
          },
          renderInterim(en, ru) {
            const wsMs = state.audioT0 === null ? 0 : performance.now() - state.audioT0;
            const r = ui.renderInterim(en, ru);
            const enNode = document.getElementById("live-en");
            const ruNode = document.getElementById("live-ru");
            recordPaint("interim", en, ru, wsMs, () =>
              visibleText(enNode, en) && visibleText(ruNode, ru));
            return r;
          },
          renderFinal(en, ru) {
            const wsMs = state.audioT0 === null ? 0 : performance.now() - state.audioT0;
            const history = document.getElementById("history");
            const prevFirst = history?.firstElementChild ?? null;
            const r = ui.renderFinal(en, ru);
            const row = history?.firstElementChild ?? null;
            const inserted = row && row !== prevFirst ? row : null;
            recordPaint("final", en, ru, wsMs, () =>
              visibleText(inserted?.querySelector(".result-en"), en) &&
              visibleText(inserted?.querySelector(".result-ru"), ru));
            return r;
          },
          showError(code, msg) { state.errors.push(String(code)); return ui.showError(code, msg); },
          endSession(msg, st) { state.stopped = true; const r = ui.endSession(msg, st); finish(); return r; },
        };
      };
    },
  });

  window.__BENCH_RUN__ = ({ pcmBase64, frameBytes, bps, timeoutMs }) => {
    const raw = atob(pcmBase64);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) bytes[i] = raw.charCodeAt(i);
    state.pcm = bytes; state.frameBytes = frameBytes; state.bps = bps;
    state.startedAt = performance.now();
    const promise = new Promise((resolve) => {
      state.resolve = resolve;
      setTimeout(() => { state.stopped = true; state.fatal = "browser_timeout"; finish(); }, timeoutMs);
    });
    document.getElementById("toggle").click();
    return promise;
  };
})();
