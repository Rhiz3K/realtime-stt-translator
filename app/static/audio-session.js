(() => {
  "use strict";

  const toggle = document.getElementById("toggle");
  const forceFinish = document.getElementById("force-finish");
  const status = document.getElementById("status");
  const provider = document.getElementById("dashboard").dataset.audioProvider === "OpenAI" ? "OpenAI" : "Google";
  const ui = window.createTranslatorUI();
  const {clearInterim, renderInterim, renderFinal} = ui;
  // Half a second of PCM. Abort explicitly before latency can grow into
  // seconds or a recovered connection can exceed the server's burst limit.
  const MAX_BUFFERED_AUDIO_BYTES = 16000;
  // Room for a 12,000-code-point draft and its final, even with six-byte
  // JSON escapes. Every text send leaves space for the ASCII Stop message.
  const MAX_BUFFERED_TEXT_BYTES = 160 * 1024;
  const STOP_MESSAGE = JSON.stringify({type: "stop"});
  const encoder = new TextEncoder();
  const DRAIN_ACTION_DELAY_MS = 10000;

  let socket = null;
  let mediaStream = null;
  let audioContext = null;
  let sourceNode = null;
  let captureNode = null;
  let silentGain = null;
  let phase = "idle";
  let stopSent = false;
  let generation = 0;
  let flushTimer = null;
  let drainTimer = null;
  let errorShown = false;
  let hadInput = false;
  let terminalErrorReceived = false;
  let speech = null;
  let primary = false;
  let fallbackPending = false;
  let retryBackup = false;

  function setStatus(text, state = "idle") {
    status.textContent = text;
    status.dataset.state = state;
  }

  function updateButton() {
    toggle.dataset.active = String(phase !== "idle");
    toggle.disabled = phase === "draining" && !fallbackPending;
    if (phase === "idle") toggle.textContent = retryBackup ? `Spustit zálohu ${provider}` : "Spustit mikrofon";
    else if (phase === "starting") toggle.textContent = "Zrušit spuštění";
    else if (phase === "listening") toggle.textContent = "Zastavit";
    else toggle.textContent = fallbackPending ? "Zrušit přepnutí" : "Dokončuji…";
  }

  function showError(code, detail) {
    const messages = {
      audio_too_large: "Zvukový rámec je příliš velký.",
      audio_rate_exceeded: "Zvuk přicházel rychleji než v reálném čase.",
      invalid_audio: "Prohlížeč odeslal neplatný zvuk.",
      invalid_message: "Prohlížeč odeslal neplatný přepis.",
      transcript_too_large: "Přepis překročil bezpečnou délku. Spusťte novou relaci.",
      transcript_rate_exceeded: "Přepisy přicházely příliš rychle. Relace byla zastavena.",
      speech_denied: "Rozpoznávání nebo mikrofon nebyl povolen. Povolte jej v prohlížeči.",
      server_busy: "Server právě obsluhuje maximum živých relací.",
      settings_unavailable: "Server nemůže načíst nastavení titulků. Obraťte se na správce.",
      audio_idle: "Server 30 sekund neobdržel zvuk. Zkontrolujte mikrofon a spusťte relaci znovu.",
      [`${provider.toLowerCase()}_rate_limited`]: `Služba ${provider} je právě vytížená. Zkuste to za chvíli.`,
      [`${provider.toLowerCase()}_timeout`]: `Služba ${provider} neodpověděla včas.`,
      [`${provider.toLowerCase()}_unavailable`]: `Služba ${provider} je dočasně nedostupná.`,
      interim_translation_failed: "Průběžný překlad je dočasně nedostupný. Finální překlad pokračuje.",
      translation_failed: "Jeden konečný překlad se nepodařilo vytvořit.",
      transcription_incomplete: "Závěr řeči nebyl potvrzen. Hotové překlady zůstávají; poslední část může chybět.",
      audio_backpressure: "Přenos zvuku se zpozdil. Relace byla zastavena a závěr může chybět.",
      translation_backlog_full: "Překlad nestíhá přijímanou řeč. Spusťte novou relaci.",
      session_limit: "Relace dosáhla časového limitu. Po dokončení překladů spusťte novou.",
      audio_unavailable: "Tento prohlížeč neumí bezpečně zpracovat mikrofon.",
      session_failed: "Relace byla přerušena. Zkuste ji spustit znovu."
    };
    errorShown = true;
    const message = detail || messages[code] || "Překlad se nepodařilo dokončit.";
    if (code === "transcription_incomplete") {
      setStatus(detail || "Zastaveno · závěr nepotvrzen", "warning");
    } else if (code !== "translation_failed" || !terminalErrorReceived) {
      setStatus(message, "error");
    }
    ui.showError(code, message);
  }

  function stopMicrophone() {
    const stream = mediaStream;
    mediaStream = null;
    stream?.getTracks().forEach(track => {
      track.onended = null;
      track.stop();
    });
  }

  function releaseAudio(keepContext = false) {
    speech?.dispose();
    speech = null;
    if (audioContext) audioContext.onstatechange = null;
    if (sourceNode) sourceNode.disconnect();
    if (captureNode) {
      captureNode.onprocessorerror = null;
      captureNode.port.onmessage = null;
      captureNode.port.close();
      captureNode.disconnect();
    }
    if (silentGain) silentGain.disconnect();
    sourceNode = null;
    captureNode = null;
    silentGain = null;
    stopMicrophone();
    if (keepContext) return;
    const closingContext = audioContext;
    audioContext = null;
    if (closingContext && closingContext.state !== "closed") {
      // Tracks and graph are detached. A pending resume/close must not lock
      // the controls or regain ownership when the next session starts.
      void closingContext.close().catch(() => {});
    }
  }

  function isCurrent(run, activeSocket) {
    return run === generation && socket === activeSocket;
  }

  function finishFlush(confirmed) {
    if (flushTimer === null) return;
    clearTimeout(flushTimer);
    flushTimer = null;
    if (!confirmed) {
      showError("transcription_incomplete", "Zpracování posledního zvukového rámce nebylo potvrzeno. Závěr řeči může chybět.");
    }
  }

  function reset({completed = false, keepContext = false, closeCode = 1000} = {}) {
    ++generation;
    finishFlush(false);
    clearTimeout(drainTimer);
    drainTimer = null;
    forceFinish.hidden = true;
    const closingSocket = socket;
    socket = null;
    releaseAudio(keepContext);
    if (closingSocket && closingSocket.readyState < WebSocket.CLOSING) {
      closingSocket.close(closeCode);
    }
    fallbackPending = false;
    phase = "idle";
    stopSent = false;
    updateButton();
    if (!errorShown) setStatus(completed ? "Zastaveno" : "Připraveno");
    ui.endSession(status.textContent, status.dataset.state);
  }

  function beginDrain() {
    if (phase !== "draining") {
      phase = "draining";
      ui.stopping();
      if (socket) offerForceFinish(generation, socket);
    }
    updateButton();
  }

  function offerForceFinish(run, activeSocket) {
    if (drainTimer !== null) return;
    // Healthy FIFO drains can take minutes. Only an explicit click abandons
    // them. A half-open connection must still leave the user an exit.
    drainTimer = setTimeout(() => {
      if (isCurrent(run, activeSocket) && phase === "draining") forceFinish.hidden = false;
    }, DRAIN_ACTION_DELAY_MS);
  }

  function warnTextBackpressure() {
    showError("transcription_incomplete", "Síť nestíhá odesílat přepisy. Poslední část řeči může chybět.");
  }

  function sendStop(run, activeSocket) {
    if (!isCurrent(run, activeSocket) || stopSent) return;
    stopSent = true;
    finishFlush(false);
    releaseAudio(fallbackPending);
    if (activeSocket.readyState !== WebSocket.OPEN) {
      showError("transcription_incomplete");
      reset();
      return;
    }
    if (primary && activeSocket.bufferedAmount + STOP_MESSAGE.length > MAX_BUFFERED_TEXT_BYTES) {
      warnTextBackpressure();
      reset({closeCode: 4000});
      return;
    }
    if (!primary && activeSocket.bufferedAmount > MAX_BUFFERED_AUDIO_BYTES) {
      showError("audio_backpressure");
      reset({closeCode: 4000});
      return;
    }
    activeSocket.send(STOP_MESSAGE);
  }

  function captureInterrupted(run) {
    if (run !== generation || stopSent || phase === "idle") return;
    fallbackPending = false;
    const wasStarting = phase === "starting";
    beginDrain();
    showError("transcription_incomplete", "Záznam mikrofonu byl přerušen. Závěr řeči nebyl potvrzen.");
    if (wasStarting) reset();
    else sendStop(run, socket);
  }

  function speechFailed(run, activeSocket, code) {
    if (!isCurrent(run, activeSocket) || phase !== "listening") return;
    if (code === "track-ended") { captureInterrupted(run); return; }
    const denied = ["not-allowed", "service-not-allowed"].includes(code);
    fallbackPending = !denied && code !== "aborted";
    beginDrain();
    if (denied) {
      if (hadInput) showError("transcription_incomplete");
      showError("speech_denied");
    } else if (fallbackPending) {
      showError("transcription_incomplete", `Web Speech vypadl. Část řeči před spuštěním zálohy ${provider} může chybět.`);
      setStatus(`Web Speech nedostupný · dokončuji překlady před přepnutím na zálohu ${provider}…`, "warning");
    } else {
      showError("transcription_incomplete", "Rozpoznávání řeči bylo přerušeno. Závěr řeči nebyl potvrzen.");
    }
    sendStop(run, activeSocket);
  }

  function beginSpeech(run, activeSocket) {
    speech = window.createSpeechCapture({
      audioTrack: mediaStream.getAudioTracks()[0],
      onTranscript(type, text) {
        if (!isCurrent(run, activeSocket) || stopSent) return;
        // A lost reset reply must not leave a withdrawn draft in history.
        if (phase === "draining" && type === "interim" && !text) clearInterim();
        if (activeSocket.readyState !== WebSocket.OPEN) return;
        const message = JSON.stringify({type, text});
        const available = MAX_BUFFERED_TEXT_BYTES - activeSocket.bufferedAmount - STOP_MESSAGE.length;
        if (message.length > available || encoder.encode(message).byteLength > available) {
          beginDrain();
          warnTextBackpressure();
          sendStop(run, activeSocket);
          return;
        }
        activeSocket.send(message);
        if (text) hadInput = true;
      },
      onFirstStt(value) {
        if (isCurrent(run, activeSocket)) ui.telemetry({first_stt_ms: value});
      },
      onFailure(code) { speechFailed(run, activeSocket, code); },
      onStopped(confirmed) {
        if (!isCurrent(run, activeSocket)) return;
        if (!confirmed) showError("transcription_incomplete");
        sendStop(run, activeSocket);
      }
    });
    speech.start();
  }

  function offerBackupRetry() {
    retryBackup = true;
    errorShown = true;
    setStatus(`Pro pokračování spusťte zálohu ${provider} tlačítkem.`, "warning");
    reset();
  }

  async function beginCapture(run, reuseContext) {
    if (run !== generation || phase !== "starting" || captureNode) return;
    if (!audioContext || !mediaStream) throw new Error("Audio capture is not ready.");
    const activeSocket = socket;
    const activeContext = audioContext;
    if (reuseContext && activeContext.state !== "running") { offerBackupRetry(); return; }

    sourceNode = audioContext.createMediaStreamSource(mediaStream);
    captureNode = new AudioWorkletNode(audioContext, "pcm16-capture");
    const activeCapture = captureNode;
    silentGain = audioContext.createGain();
    silentGain.gain.value = 0;
    captureNode.onprocessorerror = () => {
      if (isCurrent(run, activeSocket) && captureNode === activeCapture) captureInterrupted(run);
    };
    captureNode.port.onmessage = (event) => {
      if (!isCurrent(run, activeSocket) || captureNode !== activeCapture) return;
      if (event.data instanceof ArrayBuffer) {
        if (activeSocket.readyState === WebSocket.OPEN && !stopSent) {
          if (primary) {
            // The primary path uses PCM only for the local meter and watchdog.
            if (phase === "listening") {
              hadInput = true;
              ui.audioFrame(event.data);
              speech?.audioFrame(event.data);
            }
            return;
          }
          if (activeSocket.bufferedAmount + event.data.byteLength > MAX_BUFFERED_AUDIO_BYTES) {
            showError("audio_backpressure");
            reset({closeCode: 4000});
            return;
          }
          activeSocket.send(event.data);
          hadInput = true;
          ui.audioFrame(event.data);
        }
      } else if (event.data && event.data.type === "flushed" && !primary && phase === "draining") {
        finishFlush(true);
        sendStop(run, activeSocket);
      }
    };
    if (activeContext.state !== "running") await activeContext.resume();
    if (!isCurrent(run, activeSocket) || phase !== "starting") return;
    if (activeContext.state !== "running" || mediaStream.getAudioTracks()[0].readyState === "ended") {
      captureInterrupted(run);
      return;
    }
    sourceNode.connect(captureNode);
    captureNode.connect(silentGain);
    silentGain.connect(audioContext.destination);
    ui.connected();
    phase = "listening";
    retryBackup = false;
    updateButton();
    setStatus("Poslouchám…", "live");
    if (primary) beginSpeech(run, activeSocket);
  }

  async function start(forceBackup = false) {
    if (phase !== "idle") return;
    const reuseContext = audioContext !== null;
    const run = ++generation;
    phase = "starting";
    errorShown = false;
    hadInput = false;
    terminalErrorReceived = false;
    retryBackup = forceBackup;
    primary = !forceBackup && Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);
    document.getElementById("stt-engine").textContent = primary ? "Web Speech" : `${provider} záloha`;
    ui.beginSession();
    updateButton();
    setStatus("Čekám na mikrofon…");
    try {
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      if (!AudioContextClass || !window.AudioWorkletNode) {
        throw new Error("AudioWorklet není v tomto prohlížeči dostupný.");
      }
      if (!reuseContext) {
        try {
          audioContext = new AudioContextClass({sampleRate: 16000, latencyHint: "interactive"});
        } catch (_) {
          audioContext = new AudioContextClass({latencyHint: "interactive"});
        }
      }

      // Automatic fallback keeps only the context activated by the Start
      // click. Its old track and graph were released before the text drain.
      const activeContext = audioContext;
      activeContext.onstatechange = () => {
        if (run !== generation || audioContext !== activeContext || activeContext.state === "running") return;
        if (phase === "starting" && reuseContext) offerBackupRetry();
        else if (phase !== "starting") captureInterrupted(run);
      };
      const audioReady = reuseContext ? Promise.resolve() : Promise.all([
        activeContext.resume(),
        activeContext.audioWorklet.addModule("/static/pcm-worklet.js")
      ]);
      const microphoneReady = navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true
        }
      }).then((stream) => {
        if (run !== generation || phase !== "starting") {
          stream.getTracks().forEach((track) => track.stop());
          return null;
        }
        mediaStream = stream;
        const track = stream.getAudioTracks()[0];
        track.onended = () => {
          if (mediaStream === stream) captureInterrupted(run);
        };
        if (track.readyState === "ended") track.onended();
        return stream;
      });
      const [, acquiredStream] = await Promise.all([audioReady, microphoneReady]);
      if (run !== generation || !acquiredStream) return;
      const protocol = location.protocol === "https:" ? "wss:" : "ws:";
      ui.connecting();
      const activeSocket = new WebSocket(`${protocol}//${location.host}/ws/${primary ? "transcript" : "audio"}`);
      socket = activeSocket;
      activeSocket.binaryType = "arraybuffer";
      activeSocket.addEventListener("open", () => {
        if (isCurrent(run, activeSocket) && phase === "starting") {
          setStatus(primary ? "Připojuji překlad…" : `Připojuji zálohu ${provider}…`);
        }
      });
      activeSocket.addEventListener("message", async (event) => {
        if (!isCurrent(run, activeSocket)) return;
        let message;
        try { message = JSON.parse(event.data); } catch (_) { return; }
        if (!message || typeof message.type !== "string") return;
        if (message.type === "ready") {
          try { await beginCapture(run, reuseContext); }
          catch (error) {
            if (!isCurrent(run, activeSocket)) return;
            showError("audio_unavailable");
            reset();
          }
        } else if (message.type === "interim_reset") {
          clearInterim();
        } else if (
          (message.type === "interim" || message.type === "final") &&
          typeof message.en === "string" && typeof message.ru === "string"
        ) {
          if (message.type === "interim" && phase === "draining") return;
          if (message.type === "interim") renderInterim(message.en, message.ru);
          else renderFinal(message.en, message.ru);
          if (phase === "listening") {
            errorShown = false;
            setStatus("Poslouchám…", "live");
          }
        } else if (message.type === "telemetry") {
          ui.telemetry(message);
        } else if (message.type === "error") {
          if (message.code === "interim_translation_failed" && phase === "draining") return;
          if (!["translation_failed", "interim_translation_failed"].includes(message.code)) {
            fallbackPending = false;
            beginDrain();
            if (primary && message.code === "session_limit" && hadInput) {
              ui.showError("transcription_incomplete", "Časový limit přerušil Web Speech. Rozpracovaný závěr nemusí být úplný.");
            }
            terminalErrorReceived = message.code !== "session_limit";
            stopSent = true;
            finishFlush(false);
            releaseAudio();
          }
          showError(message.code);
        } else if (message.type === "ended") {
          // All accepted finals precede ended on this socket. A lost close
          // handshake must not pin the UI or start a second drain.
          const useBackup = fallbackPending;
          if (useBackup && audioContext?.state !== "running") { offerBackupRetry(); return; }
          reset({completed: true, keepContext: useBackup});
          if (useBackup) void start(true);
        }
      });
      activeSocket.addEventListener("error", () => {
        if (!isCurrent(run, activeSocket)) return;
        fallbackPending = false;
        if (phase === "starting") { showError("session_failed"); reset(); return; }
        beginDrain();
        showError("session_failed");
        stopSent = true;
        finishFlush(false);
        releaseAudio();
      });
      activeSocket.addEventListener("close", () => {
        if (!isCurrent(run, activeSocket)) return;
        // A transport close alone does not confirm that Stop drained the tail.
        if (!terminalErrorReceived) {
          if (phase === "draining" && (hadInput || fallbackPending)) showError("transcription_incomplete");
          else if (phase !== "draining" && !errorShown) showError("session_failed");
        }
        reset();
      });
    } catch (error) {
      if (run !== generation) return;
      errorShown = true;
      setStatus("Mikrofon není dostupný nebo nebyl povolen.", "error");
      reset();
    }
  }

  function stop() {
    if (fallbackPending) {
      fallbackPending = false;
      releaseAudio();
      updateButton();
      setStatus("Přepnutí zrušeno · závěr nepotvrzen", "warning");
      return;
    }
    if (phase === "starting") {
      reset();
      return;
    }
    if (phase !== "listening") return;
    const run = generation;
    const activeSocket = socket;
    beginDrain();
    setStatus("Dokončuji překlad…");
    if (primary) {
      // Recognition owns its microphone. Give stop() its final-result chance
      // before closing either the recognizer or the translation WebSocket.
      speech?.stop();
      return;
    }
    stopMicrophone();
    if (sourceNode) sourceNode.disconnect();
    const missingFlush = () => sendStop(run, activeSocket);
    flushTimer = setTimeout(missingFlush, 250);
    try { captureNode.port.postMessage({type: "flush"}); }
    catch (_) { missingFlush(); }
  }

  toggle.addEventListener("click", () => {
    if (phase === "idle") void start(retryBackup);
    else stop();
  });

  forceFinish.addEventListener("click", () => {
    if (phase !== "draining" || forceFinish.hidden) return;
    showError("transcription_incomplete", "Čekání na dokončení bylo ukončeno. Některé překlady mohly zůstat nedoručené.");
    reset();
  });

  window.addEventListener("beforeunload", () => {
    if (phase !== "idle") reset();
  });
})();
