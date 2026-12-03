const fileInput = document.getElementById("file-input");
const dropzone  = document.getElementById("dropzone");
const els = {
  empty: document.getElementById("empty"),
  loading: document.getElementById("loading"),
  error: document.getElementById("error"),
  result: document.getElementById("result"),
  verdict: document.getElementById("verdict"),
  label: document.getElementById("verdict-label"),
  conf: document.getElementById("verdict-conf"),
  description: document.getElementById("description"),
  unsure: document.getElementById("unsure"),
  slice: document.getElementById("img-slice"),
  heat: document.getElementById("img-heat"),
  bars: document.getElementById("bars"),
};

function show(state) {
  els.empty.hidden   = state !== "empty";
  els.loading.hidden = state !== "loading";
  els.error.hidden   = state !== "error";
  els.result.hidden  = state !== "result";
}

const pct = p => (p * 100).toFixed(1) + "%";

function render(data) {
  els.verdict.className = "verdict " + data.code;
  els.label.textContent = data.label;
  els.conf.textContent = pct(data.confidence) + " confidence";
  els.description.textContent = data.description;
  els.unsure.hidden = !data.unsure;
  els.slice.src = data.image;
  els.heat.src = data.heatmap;

  els.bars.innerHTML = "";
  data.probabilities.forEach(item => {
    const row = document.createElement("div");
    row.className = "bar-row " + item.code;
    const name = document.createElement("span");
    name.textContent = item.label;
    const track = document.createElement("div");
    track.className = "bar-track";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = "0%";
    track.appendChild(fill);
    const value = document.createElement("span");
    value.className = "bar-value";
    value.textContent = pct(item.p);
    row.append(name, track, value);
    els.bars.appendChild(row);
    requestAnimationFrame(() => { fill.style.width = (item.p * 100) + "%"; });
  });
  show("result");
}

async function send(formData) {
  show("loading");
  try {
    const res = await fetch("/predict", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Something went wrong.");
    render(data);
  } catch (err) {
    els.error.textContent = err.message || "Something went wrong.";
    show("error");
  }
}

function sendFile(file) {
  if (!file) return;
  const fd = new FormData();
  fd.append("image", file);
  send(fd);
}

fileInput.addEventListener("change", () => { sendFile(fileInput.files[0]); fileInput.value = ""; });

["dragenter", "dragover"].forEach(ev => dropzone.addEventListener(ev, e => {
  e.preventDefault(); dropzone.classList.add("dragover");
}));
["dragleave", "drop"].forEach(ev => dropzone.addEventListener(ev, e => {
  e.preventDefault(); dropzone.classList.remove("dragover");
}));
dropzone.addEventListener("drop", e => sendFile(e.dataTransfer.files[0]));

document.querySelectorAll(".sample").forEach(btn => btn.addEventListener("click", () => {
  const fd = new FormData();
  fd.append("sample", btn.dataset.sample);
  send(fd);
}));

show("empty");
