/*
 * MiniLLM web client: theme mode, voice recording with voice-activity detection,
 * spoken-reply handling (hands-free), keyboard shortcuts.
 * Audio is recorded in the browser, encoded as 16 kHz mono WAV and transcribed
 * offline on the server (Whisper).
 */
(() => {
  if (window.MiniLLM) return;
  const MI = (window.MiniLLM = {});
  const $ = (s) => document.querySelector(s);

  const MSG_LOUD =
    "Your microphone is overloaded: it records loud noise even in silence. Lower the " +
    "input volume (Ubuntu: Settings > Sound > Input, about 40–60 %) and try again.";

  /* ---------------- theme: system / dark / light ---------------- */
  // ?__theme=dark|light in the URL overrides the saved choice for this page.
  const urlMode = new URLSearchParams(location.search).get("__theme");
  MI.mode = ["dark", "light"].includes(urlMode)
    ? urlMode
    : localStorage.getItem("minillm-theme") || "system";
  const systemDark = () => {
    const m = document.getElementById("mi-sys");
    return m ? m.dataset.dark === "1" : true;
  };
  const applyMode = () => {
    const dark = MI.mode === "dark" || (MI.mode === "system" && systemDark());
    if (document.body && document.body.classList.contains("dark") !== dark)
      document.body.classList.toggle("dark", dark);
  };
  MI.setTheme = (mode) => {
    MI.mode = ["system", "dark", "light"].includes(mode) ? mode : "system";
    localStorage.setItem("minillm-theme", MI.mode);
    applyMode();
    return MI.mode;
  };
  MI.cycleTheme = () => {
    const order = ["system", "dark", "light"];
    return MI.setTheme(order[(order.indexOf(MI.mode) + 1) % 3]);
  };
  // Apply at once, and again whenever Gradio changes the body's dark class.
  const watchBody = () => {
    applyMode();
    new MutationObserver(applyMode).observe(document.body, {
      attributes: true, attributeFilter: ["class"] });
  };
  if (document.body) watchBody();
  else document.addEventListener("DOMContentLoaded", watchBody);
  setInterval(applyMode, 400);  // also picks up the desktop's dark/light changes

  /* ---------------- voice bar ---------------- */
  const vbar = () => $("#mi-voicebar");
  let hideTimer = null;
  const bar = (icon, msg, o = {}) => {
    const b = vbar();
    if (!b) return;
    const ico = b.querySelector(".ico");
    ico.className = "ico mi-ic mi-ic-" + icon;
    ico.style.color = o.color || "";
    b.querySelector(".msg").textContent = msg;
    b.querySelector(".meter").style.display = o.meter ? "flex" : "none";
    b.querySelector(".done").style.display = o.done ? "" : "none";
    b.querySelector(".cancel").style.display = o.cancel === false ? "none" : "";
    b.classList.add("show");
    clearTimeout(hideTimer);
    if (o.hideAfter) hideTimer = setTimeout(hideBar, o.hideAfter);
    MI.barState = icon;
  };
  const hideBar = () => {
    const b = vbar();
    if (b) b.classList.remove("show");
    MI.barState = null;
  };
  const meter = (level) => {
    const bars = document.querySelectorAll("#mi-voicebar .meter i");
    const lit = Math.round(level * bars.length);
    bars.forEach((b, i) => (b.className = i < lit ? (i < 10 ? "g" : i < 13 ? "y" : "r") : ""));
  };
  const css = (name) =>
    getComputedStyle(document.body).getPropertyValue(name).replace("!important", "").trim();

  /* ---------------- recording ---------------- */
  MI.rec = null;
  const rms = (d) => {
    let m = 0;
    for (const x of d) m += x;
    m /= d.length;
    let s = 0;
    for (const x of d) s += (x - m) * (x - m);
    return Math.sqrt(s / d.length);
  };
  const clipping = (d) => {
    let c = 0;
    for (const x of d) if (Math.abs(x) >= 0.98) c++;
    return c / d.length;
  };

  const stopRec = (r) => {
    r.done = true;
    try {
      r.proc.disconnect();
      r.src.disconnect();
    } catch (e) {}
    r.stream.getTracks().forEach((t) => t.stop());
    r.ctx.close();
    if (MI.rec === r) MI.rec = null;
    const mic = $("#mi-mic");
    if (mic) mic.classList.remove("listening");
    meter(0);
  };
  const fail = (r, msg) => {
    stopRec(r);
    bar("warning", msg, { cancel: false, hideAfter: 9000, color: css("--mi-warning") });
  };

  const handle = (r, d) => {
    if (r.done) return;
    const lv = rms(d);
    const ms = (d.length / r.rate) * 1000;
    meter(Math.min(1, Math.sqrt(lv / 0.2)));
    if (r.thr === null) {
      // Microphones often send a flat signal while starting, and browser noise
      // suppression sends exact silence in quiet rooms: skip flat frames.
      if (lv < 1e-5) {
        r.flat += ms;
        if (r.flat >= 1000 && clipping(d) > 0.5) return fail(r, MSG_LOUD);
        if (r.flat >= 8000)
          return fail(r, "The microphone sends no sound. Check that it is not muted and that " +
                         "the browser uses the right input device.");
        return;
      }
      if (r.flat >= 300 && r.calib.length === 0) {
        // Silence was already measured (noise suppression): no need to calibrate.
        r.thr = 0.009;
        r.t0 = performance.now();
        return handle(r, d);
      }
      r.calib.push(lv);
      r.clip.push(clipping(d));
      r.pre.push(d);
      if (r.calib.length * ms >= 300) {
        const s = [...r.calib].sort((a, b) => a - b);
        const c = [...r.clip].sort((a, b) => a - b);
        const noise = s[Math.floor(s.length / 2)];
        if (noise > 0.18 || c[Math.floor(c.length / 2)] > 0.05) return fail(r, MSG_LOUD);
        r.thr = Math.max(noise * 2.5, 0.009);
        r.t0 = performance.now();
      }
      return;
    }
    if (!r.started) {
      r.pre.push(d);
      if (r.pre.length > 8) r.pre.shift();
      r.voiced = lv > r.thr ? r.voiced + 1 : 0;
      if (r.voiced >= 2) {
        r.started = true;
        r.chunks.push(...r.pre);
      } else if (performance.now() - r.t0 > 8000) {
        return fail(r, "No speech detected. Check the microphone and speak within 8 seconds.");
      }
      return;
    }
    r.chunks.push(d);
    r.silent = lv < r.thr * 0.8 ? r.silent + ms : 0;
    if (r.silent >= 1000 || r.chunks.length * ms >= 30000) MI.finish();
  };

  const start = async () => {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      bar("warning", "Microphone access needs http://localhost or https.", {
        cancel: false, hideAfter: 6000, color: css("--mi-warning") });
      return;
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: false },
      });
    } catch (e) {
      bar("warning", "Microphone unavailable: " + e.message, {
        cancel: false, hideAfter: 6000, color: css("--mi-warning") });
      return;
    }
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(2048, 1, 1);
    const r = (MI.rec = {
      stream, ctx, src, proc, rate: ctx.sampleRate, chunks: [], pre: [], calib: [], clip: [],
      thr: null, started: false, voiced: 0, silent: 0, flat: 0, done: false, t0: performance.now(),
    });
    proc.onaudioprocess = (ev) => handle(r, new Float32Array(ev.inputBuffer.getChannelData(0)));
    src.connect(proc);
    proc.connect(ctx.destination);
    const mic = $("#mi-mic");
    if (mic) mic.classList.add("listening");
    bar("mic", "Listening… speak now (pauses end the recording)", {
      meter: true, done: true, color: css("--mi-accent") });
  };

  const toWavBase64 = (chunks, rate) => {
    let n = 0;
    for (const c of chunks) n += c.length;
    const all = new Float32Array(n);
    let o = 0;
    for (const c of chunks) {
      all.set(c, o);
      o += c.length;
    }
    const target = 16000;
    const ratio = rate / target;
    const len = Math.floor(all.length / ratio);
    const pcm = new Int16Array(len);
    for (let i = 0; i < len; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(all.length, Math.floor((i + 1) * ratio));
      let s = 0;
      for (let j = start; j < end; j++) s += all[j];
      const v = Math.max(-1, Math.min(1, s / Math.max(1, end - start)));
      pcm[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
    }
    const buf = new ArrayBuffer(44 + pcm.length * 2);
    const dv = new DataView(buf);
    const w = (p, s) => [...s].forEach((ch, i) => dv.setUint8(p + i, ch.charCodeAt(0)));
    w(0, "RIFF"); dv.setUint32(4, 36 + pcm.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
    dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
    dv.setUint32(24, target, true); dv.setUint32(28, target * 2, true);
    dv.setUint16(32, 2, true); dv.setUint16(34, 16, true); w(36, "data");
    dv.setUint32(40, pcm.length * 2, true);
    new Int16Array(buf, 44).set(pcm);
    const bytes = new Uint8Array(buf);
    let bin = "";
    for (let i = 0; i < bytes.length; i += 0x8000)
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    return btoa(bin);
  };

  const setTextbox = (sel, value) => {
    const ta = document.querySelector(sel + " textarea, " + sel + " input");
    if (!ta) return false;
    const proto = ta.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, "value").set.call(ta, value);
    ta.dispatchEvent(new Event("input", { bubbles: true }));
    return true;
  };

  MI.finish = () => {
    const r = MI.rec;
    if (!r) return;
    if (!r.started) {
      stopRec(r);
      hideBar();
      return;
    }
    stopRec(r);
    const wav = toWavBase64(r.chunks, r.rate);
    bar("edit", "Transcribing…", { cancel: false, color: css("--mi-accent") });
    if (setTextbox("#mi-voice-data", wav)) {
      setTimeout(() => {
        const b = $("#mi-voice-submit");
        if (b) b.click();
      }, 80);
    }
  };
  MI.toggleMic = () => {
    if (MI.rec) return MI.finish();
    stopAudio();
    start();
  };

  /* ---------------- spoken replies ---------------- */
  // The server returns the reply's speech to a hidden audio component; its cached
  // file URL is played here, so play/stop/ended (hands-free) are under our control.
  MI.player = new Audio();
  let lastUrl = null;
  const replyUrl = () => {
    const box = $("#mi-reply-audio");
    if (!box) return null;
    const a = box.querySelector("a.download-link[href], a[download][href]");
    if (a) return a.href;
    const au = box.querySelector("audio[src]");
    return au ? au.src : null;
  };
  const playing = () => !MI.player.paused && !MI.player.ended;
  const stopAudio = () => {
    if (playing()) {
      MI.player.pause();
      MI.player.currentTime = 0;
    }
  };
  MI.player.addEventListener("play", () => {
    MI.skipHandsFree = false;
    bar("speaker", "Speaking…", { color: css("--mi-success") });
  });
  MI.player.addEventListener("pause", () => { if (MI.barState === "speaker") hideBar(); });
  MI.player.addEventListener("ended", () => {
    if (MI.barState === "speaker") hideBar();
    const hf = $("#mi-handsfree input");
    if (hf && hf.checked && !MI.skipHandsFree) setTimeout(() => { if (!MI.rec) start(); }, 400);
  });
  MI.cancel = () => {
    if (MI.rec) {
      stopRec(MI.rec);
      hideBar();
      return;
    }
    MI.skipHandsFree = true;
    stopAudio();
    hideBar();
  };
  setInterval(() => {
    const url = replyUrl();
    if (url && url !== lastUrl) {
      lastUrl = url;
      if (!MI.rec) {
        MI.player.src = url;
        MI.player.play().catch(() => {
          bar("warning", "Click anywhere on the page once to allow spoken replies.", {
            cancel: false, hideAfter: 6000, color: css("--mi-warning") });
        });
      }
    } else if (!url) lastUrl = null;
    // "Transcribing…" ends when the server has taken the recording.
    if (MI.barState === "edit") {
      const ta = document.querySelector("#mi-voice-data textarea");
      if (ta && ta.value === "") hideBar();
    }
  }, 250);

  /* ---------------- chat menu (three dots on each chat) ---------------- */
  const sendChatAction = (req) => {
    if (setTextbox("#mi-chat-action-data", JSON.stringify(req)))
      setTimeout(() => { const b = $("#mi-chat-action"); if (b) b.click(); }, 80);
  };
  const closeChatMenu = () => {
    const m = $("#mi-chatmenu");
    if (m) m.remove();
  };
  const dialog = (title, { input = null, confirmText, danger = false, message = "" }) =>
    new Promise((resolve) => {
      const d = document.createElement("div");
      d.id = "mi-dialog";
      d.innerHTML =
        '<div class="card" role="dialog" aria-modal="true"><div class="title"></div>' +
        '<div class="text"></div>' + (input !== null ? '<input type="text" maxlength="80">' : "") +
        '<div class="buttons"><button class="cancel">Cancel</button>' +
        '<button class="ok' + (danger ? " danger" : "") + '"></button></div></div>';
      d.querySelector(".title").textContent = title;
      d.querySelector(".text").textContent = message;
      d.querySelector(".ok").textContent = confirmText;
      const field = d.querySelector("input");
      const done = (v) => { d.remove(); resolve(v); };
      d.querySelector(".cancel").onclick = () => done(null);
      d.querySelector(".ok").onclick = () => done(field ? field.value.trim() : true);
      d.addEventListener("mousedown", (e) => { if (e.target === d) done(null); });
      d.addEventListener("keydown", (e) => {
        if (e.key === "Escape") { e.stopPropagation(); done(null); }
        else if (e.key === "Enter") { e.preventDefault(); d.querySelector(".ok").click(); }
      });
      document.body.appendChild(d);
      if (field) {
        field.value = input;
        field.focus();
        field.select();
      } else d.querySelector(".ok").focus();
    });
  const openChatMenu = (btn, id, title) => {
    closeChatMenu();
    const m = document.createElement("div");
    m.id = "mi-chatmenu";
    m.setAttribute("role", "menu");
    m.innerHTML =
      '<button data-a="rename" role="menuitem"><span class="mi-ic mi-ic-edit"></span>Rename</button>' +
      '<button data-a="delete" role="menuitem" class="danger"><span class="mi-ic mi-ic-delete"></span>Delete</button>';
    document.body.appendChild(m);
    const r = btn.getBoundingClientRect();
    const left = Math.min(r.left, window.innerWidth - m.offsetWidth - 8);
    const below = r.bottom + 4 + m.offsetHeight < window.innerHeight;
    m.style.left = left + "px";
    m.style.top = (below ? r.bottom + 4 : r.top - m.offsetHeight - 4) + "px";
    m.querySelector('[data-a="rename"]').onclick = async () => {
      closeChatMenu();
      const name = await dialog("Rename chat", { input: title, confirmText: "Rename" });
      if (name && name !== title) sendChatAction({ action: "rename", id, title: name });
    };
    m.querySelector('[data-a="delete"]').onclick = async () => {
      closeChatMenu();
      const ok = await dialog("Delete chat?", {
        confirmText: "Delete", danger: true,
        message: "\u201c" + title + "\u201d will be deleted permanently." });
      if (ok) sendChatAction({ action: "delete", id });
    };
    m.querySelector("button").focus();
  };
  const addChatDots = () => {
    document.querySelectorAll("#mi-chats label").forEach((label) => {
      if (label.querySelector(".mi-dots")) return;
      const b = document.createElement("button");
      b.type = "button";
      b.className = "mi-dots";
      b.title = "Rename or delete";
      b.setAttribute("aria-label", "Chat options");
      b.innerHTML = '<span class="mi-ic mi-ic-more"></span>';
      b.addEventListener("click", (e) => {
        e.preventDefault(); // do not open the chat
        e.stopPropagation();
        const input = label.querySelector("input");
        const span = label.querySelector("span");
        if ($("#mi-chatmenu") && MI.menuFor === input.value) return closeChatMenu();
        MI.menuFor = input.value;
        openChatMenu(b, input.value, span ? span.textContent.trim() : "");
      });
      label.appendChild(b);
    });
  };
  setInterval(addChatDots, 300);
  document.addEventListener("mousedown", (e) => {
    if (!e.target.closest("#mi-chatmenu, .mi-dots")) closeChatMenu();
  });
  window.addEventListener("resize", closeChatMenu);
  document.addEventListener("scroll", closeChatMenu, true);

  /* ---------------- clicks & keys ---------------- */
  document.addEventListener("click", (e) => {
    if (e.target.closest("#mi-voicebar .done")) MI.finish();
    else if (e.target.closest("#mi-voicebar .cancel")) MI.cancel();
  });
  document.addEventListener("keydown", (e) => {
    const k = e.key;
    if (k === "F2") {
      e.preventDefault();
      MI.toggleMic();
    } else if (k === "Escape" && $("#mi-chatmenu")) {
      closeChatMenu();
    } else if (k === "Escape") {
      const settings = $("#mi-settings");
      if (settings && settings.offsetParent !== null) {
        const close = $("#mi-close-settings");
        if (close) close.click();
      } else if (MI.rec || playing()) MI.cancel();
      else {
        const stop = $("#mi-stop");
        if (stop) stop.click();
      }
    } else if (e.altKey && (k === "n" || k === "N")) {
      e.preventDefault();
      const b = $("#mi-new");
      if (b) b.click();
    } else if (e.ctrlKey && k === ",") {
      e.preventDefault();
      const b = $("#mi-settings-btn");
      if (b) b.click();
    }
  });
})();
