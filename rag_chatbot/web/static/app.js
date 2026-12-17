/* EasyGov RAG frontend — talks to the Flask API in server.py */
(() => {
  const $ = (id) => document.getElementById(id);
  const els = {
    messages: $("messages"), welcome: $("welcome"), composer: $("composer"),
    input: $("input"), send: $("send-btn"), clear: $("clear-btn"),
    fileInput: $("file-input"), dropzone: $("dropzone"), uploadStatus: $("upload-status"),
    reindex: $("reindex-btn"), fileList: $("file-list"), kbSummary: $("kb-summary"),
    pill: $("health-pill"), banner: $("key-banner"),
    sidebar: $("sidebar"), menu: $("menu-btn"), scrim: $("scrim"),
    typeFilter: $("type-filter"), factsDialog: $("facts-dialog"),
    factsTitle: $("facts-title"), factsType: $("facts-type"), factsBody: $("facts-body"),
  };

  // ---- session id (kept in the browser so the server can remember the chat) ----
  let sessionId;
  try {
    sessionId = localStorage.getItem("egr_session");
    if (!sessionId) {
      sessionId = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2));
      localStorage.setItem("egr_session", sessionId);
    }
  } catch { sessionId = "s" + Date.now(); }

  let busy = false;

  // ---- reusable HTML starter-card template ----
  const starterTemplates = [
    { icon: "✓", title: "Eligibility", detail: "Check who can apply", question: "Who is eligible? Explain the eligibility criteria simply." },
    { icon: "!", title: "Deadline & fees", detail: "Find dates and costs", question: "What is the last date and are there any fees?" },
    { icon: "□", title: "Required documents", detail: "Prepare a checklist", question: "List all documents required to apply." },
    { icon: "→", title: "How to apply", detail: "Follow the process", question: "Explain the application process step by step." },
  ];

  function renderStarterTemplates() {
    const grid = $("starter-grid");
    const template = $("starter-card-template");
    if (!grid || !template) return;
    grid.replaceChildren();
    starterTemplates.forEach((item) => {
      const card = template.content.firstElementChild.cloneNode(true);
      card.querySelector(".starter-icon").textContent = item.icon;
      card.querySelector("strong").textContent = item.title;
      card.querySelector("small").textContent = item.detail;
      card.addEventListener("click", () => ask(item.question));
      grid.appendChild(card);
    });
  }
  renderStarterTemplates();

  // ---- safe, minimal markdown renderer (escapes HTML first) ----
  const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const inline = (s) =>
    esc(s)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*(?!\s)(.+?)\*/g, "$1<em>$2</em>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\[(\d{1,2})\]/g, '<button type="button" class="cite" data-n="$1" aria-label="Source $1">$1</button>');

  function render(md) {
    const out = [];
    let list = null; // "ul" | "ol"
    const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
    for (const raw of md.replace(/\r/g, "").split("\n")) {
      const line = raw.trimEnd();
      let m;
      if ((m = line.match(/^\s*[-*•]\s+(.*)/))) {
        if (list !== "ul") { close(); out.push("<ul>"); list = "ul"; }
        out.push(`<li>${inline(m[1])}</li>`);
      } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)/))) {
        if (list !== "ol") { close(); out.push("<ol>"); list = "ol"; }
        out.push(`<li>${inline(m[1])}</li>`);
      } else if (!line.trim()) {
        close();
      } else {
        close();
        out.push(`<p>${inline(line.replace(/^#{1,6}\s+/, ""))}</p>`);
      }
    }
    close();
    return out.join("");
  }

  // ---- message helpers ----
  function scrollDown() { els.messages.scrollTop = els.messages.scrollHeight; }

  function addMessage(role) {
    if (els.welcome) { els.welcome.remove(); els.welcome = null; }
    const wrap = document.createElement("div");
    wrap.className = `msg ${role}`;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    wrap.appendChild(bubble);
    els.messages.appendChild(wrap);
    scrollDown();
    return { wrap, bubble };
  }

  function renderSources(wrap, sources) {
    if (!sources || !sources.length) return;
    const d = document.createElement("details");
    d.className = "sources";
    const s = document.createElement("summary");
    s.textContent = `Sources (${sources.length})`;
    const body = document.createElement("div");
    body.className = "sources-body";
    for (const src of sources) {
      const item = document.createElement("div");
      item.className = "src";
      item.dataset.n = src.n;
      const loc = src.page ? `${src.source}, page ${src.page}` : src.source;
      const title = document.createElement("div");
      const b = document.createElement("b");
      b.textContent = `[${src.n}] ${loc}${src.section ? " · " + src.section : ""}`;
      const sc = document.createElement("span");
      sc.className = "score";
      sc.textContent = `relevance ${(src.score * 100).toFixed(0)}%`;
      title.append(b, sc);
      const p = document.createElement("p");
      p.textContent = src.snippet.length >= 500 ? src.snippet + "…" : src.snippet;
      item.append(title, p);
      body.appendChild(item);
    }
    d.append(s, body);
    wrap.appendChild(d);
  }

  // click a [n] chip -> open sources and highlight that one
  els.messages.addEventListener("click", (e) => {
    const chip = e.target.closest(".cite");
    if (!chip) return;
    const details = chip.closest(".msg").querySelector(".sources");
    if (!details) return;
    details.open = true;
    const target = details.querySelector(`.src[data-n="${chip.dataset.n}"]`);
    if (target) {
      target.classList.remove("flash"); void target.offsetWidth; target.classList.add("flash");
      target.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  });

  // ---- chat ----
  async function ask(question) {
    if (busy || !question.trim()) return;
    busy = true; els.send.disabled = true;

    const u = addMessage("user");
    u.bubble.textContent = question;

    const bot = addMessage("bot");
    bot.bubble.innerHTML = '<span class="typing" aria-label="Thinking"><i></i><i></i><i></i></span>';

    let text = "";
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, message: question, doc_type: els.typeFilter.value }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `Request failed (${res.status})`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) continue;
          const evt = JSON.parse(line);
          if (evt.type === "sources") renderSources(bot.wrap, evt.sources);
          else if (evt.type === "token") { text += evt.text; bot.bubble.innerHTML = render(text); scrollDown(); }
          else if (evt.type === "error") throw new Error(evt.message);
        }
      }
      if (!text) bot.bubble.textContent = "No answer was returned.";
    } catch (err) {
      bot.bubble.classList.add("error");
      bot.bubble.textContent = err.message || "Network error. Please try again.";
    } finally {
      busy = false; els.send.disabled = false; els.input.focus(); scrollDown();
    }
  }

  els.composer.addEventListener("submit", (e) => {
    e.preventDefault();
    const q = els.input.value.trim();
    if (!q) return;
    els.input.value = ""; autosize();
    ask(q);
  });
  els.input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); els.composer.requestSubmit(); }
  });
  function autosize() { els.input.style.height = "auto"; els.input.style.height = Math.min(els.input.scrollHeight, 160) + "px"; }
  els.input.addEventListener("input", autosize);

  document.querySelectorAll(".chip-btn").forEach((b) =>
    b.addEventListener("click", () => { closeMenu(); ask(b.dataset.q); })
  );

  els.clear.addEventListener("click", async () => {
    try { await fetch("/api/clear", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ session_id: sessionId }) }); } catch {}
    els.messages.innerHTML = '<div class="welcome" id="welcome"><h2>Simple answers from official documents</h2><p>Ask about forms, schemes, exams, fees, deadlines or eligibility. Every answer shows the sources it came from.</p><div class="starter-grid" id="starter-grid" aria-label="Question templates"></div></div>';
    els.welcome = $("welcome");
    renderStarterTemplates();
  });

  // ---- knowledge base ----
  const FACT_LABELS = [
    ["deadlines", "Dates & deadlines"], ["fees", "Fees & amounts"], ["age_limits", "Age limits"],
    ["eligibility", "Eligibility"], ["documents_required", "Documents mentioned"],
    ["websites", "Websites"], ["emails", "Emails"], ["phones", "Phone numbers"],
    ["reference_numbers", "Reference numbers"],
  ];

  function mk(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  async function openFacts(doc) {
    els.factsTitle.textContent = doc.title || doc.name;
    els.factsType.textContent = doc.doc_type_label || "";
    els.factsBody.replaceChildren(mk("p", "muted", "Loading…"));
    els.factsDialog.showModal();
    try {
      const res = await fetch(`/api/facts/${encodeURIComponent(doc.name)}`);
      if (!res.ok) throw new Error("No facts available for this document.");
      const data = await res.json();
      const frag = document.createDocumentFragment();
      for (const [key, label] of FACT_LABELS) {
        const items = (data.facts || {})[key] || [];
        if (!items.length) continue;
        frag.appendChild(mk("h4", "", label));
        const ul = mk("ul");
        items.forEach((t) => ul.appendChild(mk("li", "", t)));
        frag.appendChild(ul);
      }
      if (!frag.childNodes.length) frag.appendChild(mk("p", "muted", "No key facts detected in this document."));
      els.factsBody.replaceChildren(frag);
    } catch (err) {
      els.factsBody.replaceChildren(mk("p", "muted", err.message));
    }
  }

  async function removeDoc(doc) {
    if (!confirm(`Remove "${doc.name}" from the knowledge base? The file will also be deleted from the docs folder.`)) return;
    try {
      const res = await fetch(`/api/documents/${encodeURIComponent(doc.name)}`, { method: "DELETE" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Could not remove the document.");
      showDocs(data.documents);
      setStatus(`Removed ${doc.name}.`);
    } catch (err) { setStatus(err.message, true); }
  }

  function showDocs(list) {
    const docs = list || [];
    els.fileList.replaceChildren();
    for (const d of docs) {
      const li = mk("li");
      const row = mk("div", "row");
      const name = mk("span", "fname", d.title || d.name);
      name.title = d.name;
      const actions = mk("span", "actions");
      const facts = mk("button", "mini", "Facts");
      facts.type = "button"; facts.setAttribute("aria-label", `Key facts of ${d.name}`);
      facts.addEventListener("click", () => openFacts(d));
      const del = mk("button", "mini danger", "\u00d7");
      del.type = "button"; del.setAttribute("aria-label", `Remove ${d.name}`);
      del.addEventListener("click", () => removeDoc(d));
      actions.append(facts, del);
      row.append(name, actions);
      const sub = mk("div", "sub");
      sub.append(mk("span", "badge", d.doc_type_label), mk("span", "", `${d.chunks} chunks`));
      li.append(row, sub);
      els.fileList.appendChild(li);
    }
    els.kbSummary.textContent = docs.length
      ? `${docs.length} document${docs.length > 1 ? "s" : ""} indexed`
      : "No documents yet. Add some below.";

    // search filter: only the document types that exist
    const current = els.typeFilter.value;
    const types = new Map(docs.map((d) => [d.doc_type, d.doc_type_label]));
    els.typeFilter.replaceChildren(new Option("All documents", ""));
    types.forEach((label, key) => els.typeFilter.appendChild(new Option(label, key)));
    els.typeFilter.value = types.has(current) ? current : "";
  }

  function setStatus(msg, isError) { els.uploadStatus.textContent = msg; els.uploadStatus.classList.toggle("error", !!isError); }

  async function upload(files) {
    if (!files.length) return;
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    setStatus("Uploading and indexing… this can take a minute.");
    try {
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok && !data.indexed) throw new Error(data.error || "Upload failed. Use PDF, Word, TXT, MD or CSV files.");
      const n = Object.keys(data.indexed || {}).length;
      const skip = (data.skipped || []).length;
      setStatus(`Indexed ${n} file${n === 1 ? "" : "s"}${skip ? `, skipped ${skip} unsupported` : ""}.`);
      showDocs(data.documents);
    } catch (err) { setStatus(err.message, true); }
    els.fileInput.value = "";
  }
  els.fileInput.addEventListener("change", () => upload([...els.fileInput.files]));
  els.dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.fileInput.click(); } });
  ["dragenter", "dragover"].forEach((t) => els.dropzone.addEventListener(t, (e) => { e.preventDefault(); els.dropzone.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((t) => els.dropzone.addEventListener(t, (e) => { e.preventDefault(); els.dropzone.classList.remove("drag"); }));
  els.dropzone.addEventListener("drop", (e) => upload([...e.dataTransfer.files]));

  els.reindex.addEventListener("click", async () => {
    setStatus("Re-indexing documents…");
    els.reindex.disabled = true;
    try {
      const res = await fetch("/api/ingest", { method: "POST" });
      const data = await res.json();
      setStatus(`Re-indexed ${Object.keys(data.indexed || {}).length} files.`);
      showDocs(data.documents);
    } catch { setStatus("Re-index failed.", true); }
    els.reindex.disabled = false;
  });

  // ---- mobile menu ----
  function openMenu() { els.sidebar.classList.add("open"); els.scrim.hidden = false; els.menu.setAttribute("aria-expanded", "true"); }
  function closeMenu() { els.sidebar.classList.remove("open"); els.scrim.hidden = true; els.menu.setAttribute("aria-expanded", "false"); }
  els.menu.addEventListener("click", openMenu);
  els.scrim.addEventListener("click", closeMenu);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenu(); });

  // ---- startup ----
  async function init() {
    try {
      const [h, s] = await Promise.all([fetch("/api/health").then((r) => r.json()), fetch("/api/documents").then((r) => r.json())]);
      els.pill.textContent = `${h.chunks} chunks · ${h.model}`;
      els.pill.classList.add("ok");
      els.banner.hidden = h.has_api_key;
      showDocs(s.documents);
    } catch {
      els.pill.textContent = "Server offline";
      els.pill.classList.add("bad");
      els.kbSummary.textContent = "Could not reach the server.";
    }
    els.input.focus();
  }
  init();
})();
