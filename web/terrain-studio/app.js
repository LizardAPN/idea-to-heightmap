"use strict";

const byId = id => document.getElementById(id);
const views = [];
const fileLimit = 8 * 1024 * 1024;
const headings = [["N", "Север"], ["E", "Восток"], ["S", "Юг"], ["W", "Запад"]];
const meters = value => new Intl.NumberFormat("ru", {maximumFractionDigits: 1}).format(value) + " м";
let server = null;
let result = null;
let busy = false;
let reading = false;
let revision = 0;

function message(value, error = false) {
  byId("feedback").textContent = value;
  byId("feedback").classList.toggle("error", error);
}

function syncControls() {
  const max = server?.max_views ?? 4;
  byId("count").textContent = views.length + " / " + max;
  byId("drop-area").disabled = reading || busy || views.length >= max;
  byId("load-example").disabled = byId("drop-area").disabled;
  for (const field of document.querySelectorAll("#view-list button, #view-list select, #extent, #resolution")) {
    field.disabled = busy || reading;
  }
  byId("predict").disabled = busy || reading || !server || !views.length ||
    views.some(view => !view.heading) || !byId("extent").validity.valid;
  byId("predict").firstChild.textContent = busy ? "Строим рельеф… " : "Построить рельеф ";
}

function showExample() {
  byId("map-image").src = "/example-relief.png";
  byId("map-image").alt = "Пример прогноза рельефа для синтетического острова";
  byId("map-caption").textContent = "Пример прогноза · joint, этап 09";
  byId("scale").textContent = "256 м";
  byId("grid-tag").textContent = "128 × 128";
  byId("legend").textContent = "Море показано синим. Светлые вершины обозначают высокие участки.";
  byId("result-stats").hidden = true;
  byId("map-controls").hidden = true;
  const link = byId("download");
  link.removeAttribute("href");
  link.setAttribute("aria-disabled", "true");
  link.firstChild.textContent = "Скачать ZIP ";
  byId("export-hint").textContent = "16-битная карта высот и параметры Terrain";
  if (views.length === 0) {
    link.href = "/example-unity.zip";
    link.download = "example-unity.zip";
    link.setAttribute("aria-disabled", "false");
    link.firstChild.textContent = "Скачать пример ";
  }
}

function inputsChanged() {
  revision++;
  result = null;
  showExample();
  message("");
  syncControls();
}

function renderViews() {
  const list = byId("view-list");
  list.replaceChildren();
  views.forEach((view, i) => {
    const row = document.createElement("li");
    row.className = "view";
    const thumb = document.createElement("img");
    thumb.src = view.image;
    thumb.alt = "";
    const open = document.createElement("button");
    open.className = "inspect-photo";
    open.type = "button";
    open.setAttribute("aria-label", "Рассмотреть " + view.name);
    open.append(thumb);
    open.addEventListener("click", () => {
      byId("photo-name").textContent = view.name;
      byId("photo-large").src = view.image;
      byId("source-photo").showModal();
    });
    const detail = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = view.name;
    name.title = view.name;
    const select = document.createElement("select");
    select.setAttribute("aria-label", "Направление взгляда для " + view.name);
    select.add(new Option("Выберите направление", ""));
    for (const [value, label] of headings) select.add(new Option("Взгляд · " + label, value));
    select.value = view.heading;
    select.addEventListener("change", () => { view.heading = select.value; inputsChanged(); });
    detail.append(name, select);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "remove";
    remove.textContent = "×";
    remove.setAttribute("aria-label", "Убрать " + view.name);
    remove.addEventListener("click", () => { views.splice(i, 1); renderViews(); inputsChanged(); });
    row.append(open, detail, remove);
    list.append(row);
  });
}

function dataURL(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Не удалось прочитать " + file.name));
    reader.readAsDataURL(file);
  });
}

async function addFiles(files) {
  if (busy || reading || !files.length) return;
  const max = server?.max_views ?? 4;
  if (files.length + views.length > max) return message("Можно загрузить до " + max + " ракурсов одного острова.", true);
  reading = true;
  syncControls();
  try {
    const items = [];
    for (const file of files) {
      if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) throw new Error("Выберите PNG, JPEG или WebP.");
      if (!file.size || file.size > fileLimit) throw new Error("У файла «" + file.name + "» недопустимый размер. Максимум — 8 МиБ.");
      const image = await dataURL(file);
      const probe = new Image();
      probe.src = image;
      await probe.decode();
      if (probe.naturalWidth * probe.naturalHeight > 16000000) throw new Error("Уменьшите «" + file.name + "» до 16 мегапикселей.");
      items.push({name: file.name, image, heading: views.length + items.length === 0 ? "N" : ""});
    }
    views.push(...items);
    renderViews();
    inputsChanged();
    if (views.some(view => !view.heading)) message("Выберите направление взгляда для каждого добавленного ракурса.");
  } catch (error) {
    message(error.name === "EncodingError" ? "Файл не удалось прочитать как изображение." : error.message, true);
  } finally { reading = false; syncControls(); }
}

function updateLayer() {
  if (!result) return;
  const layer = byId("layer").value;
  const image = byId("map-image");
  if (layer === "spread") {
    image.src = result.disagreement;
    image.alt = "Размах высот между прогнозами по ракурсам";
    byId("legend").textContent = "Размах (максимум минус минимум). Тёмный — 0 м, жёлтый — " +
      meters(result.spread_p95_m) + " и выше (95-й процентиль).";
  } else {
    const individual = layer !== "relief";
    image.src = individual ? result.views[Number(layer)].preview : result.relief;
    image.alt = individual ? "Карта по ракурсу " + result.views[Number(layer)].name : "Итоговая карта рельефа";
    byId("legend").textContent = "Море показано синим. Светлые вершины обозначают высокие участки.";
  }
}

function renderResult(data) {
  result = data;
  byId("map-caption").textContent = "Прогноз по загруженным ракурсам · " + views.length;
  const sz = data.metadata.source_shape;
  byId("grid-tag").textContent = sz.join(" × ");
  byId("scale").textContent = meters(data.metadata.terrain_size_x_m / 4);
  const select = byId("layer");
  select.replaceChildren(new Option("Итоговая карта", "relief"));
  if (data.views.length > 1) {
    select.add(new Option("Расхождение ракурсов", "spread"));
    data.views.forEach((view, i) => select.add(new Option((i + 1) + " · " + view.name, String(i))));
  }
  byId("map-controls").hidden = data.views.length < 2;
  updateLayer();
  const stats = byId("result-stats");
  stats.replaceChildren();
  const entries = [["Минимум", meters(data.height_min_m)], ["Максимум", meters(data.height_max_m)],
    ["Суша", new Intl.NumberFormat("ru", {style:"percent", maximumFractionDigits:1}).format(data.land_fraction)]];
  if (data.views.length > 1) entries.push(["Средний размах", meters(data.spread_mean_m)]);
  for (const [title, value] of entries) {
    const group = document.createElement("div"), term = document.createElement("dt"), number = document.createElement("dd");
    term.textContent = title;
    number.textContent = value;
    group.append(term, number);
    stats.append(group);
  }
  stats.hidden = false;
  const link = byId("download");
  link.href = data.download_url;
  link.download = "unity-terrain.zip";
  link.firstChild.textContent = "Скачать ZIP ";
  link.setAttribute("aria-disabled", "false");
  byId("export-hint").textContent = data.metadata.width + " × " + data.metadata.height + " · RAW16, PNG и параметры Terrain";
}

async function predict() {
  if (byId("predict").disabled) return;
  busy = true;
  const requestRevision = revision;
  syncControls();
  showExample();
  message("Модель обрабатывает ракурсы…");
  try {
    const response = await fetch("/api/predict", {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({extent_m: Number(byId("extent").value), resolution: Number(byId("resolution").value), views})});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Не удалось построить рельеф.");
    if (requestRevision !== revision) return;
    renderResult(data);
    message("Карта готова к просмотру и экспорту.");
  } catch (error) {
    result = null;
    message("Не удалось построить рельеф. " + error.message, true);
  } finally { busy = false; syncControls(); }
}

async function connect() {
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error("status");
    const status = await response.json();
    server = status;
    byId("model-status").textContent = status.model + " · " + status.device;
    byId("model-status").title = "SHA-256: " + status.checkpoint_sha256;
    byId("status-dot").className = "ready";
    if (!revision) byId("extent").value = status.default_extent_m;
    const defaultSize = Math.min(1025, Math.max(33, 2 ** Math.ceil(Math.log2(status.native_size - 1)) + 1));
    if (!revision) byId("resolution").value = String(defaultSize);
    byId("native-detail").textContent = "Выход модели " + status.native_size + " × " + status.native_size +
      ". Более плотная сетка интерполирует высоты.";
  } catch {
    byId("model-status").textContent = "Нет связи с локальной моделью";
    byId("status-dot").className = "error";
    message("Откройте адрес, который выводит python scripts/terrain_studio.py, и обновите страницу.", true);
  } finally { syncControls(); }
}

byId("drop-area").addEventListener("click", () => byId("files").click());
byId("files").addEventListener("change", event => { addFiles([...event.target.files]); event.target.value = ""; });
const drop = byId("drop-area");
for (const type of ["dragover","dragenter","dragleave","drop"]) {
  drop.addEventListener(type, event => {
    event.preventDefault();
    drop.classList.toggle("dragging", type === "dragover" || type === "dragenter");
    if (type === "drop") addFiles([...event.dataTransfer.files]);
  });
}
byId("load-example").addEventListener("click", async () => {
  try {
    const response = await fetch("/example-view.png");
    if (!response.ok) throw new Error("Пример недоступен.");
    const file = new File([await response.blob()], "Остров — пример.png", {type:"image/png"});
    await addFiles([file]);
  } catch (error) { message(error.message, true); }
});
byId("predict").addEventListener("click", predict);
byId("layer").addEventListener("change", updateLayer);
byId("resolution").addEventListener("change", inputsChanged);
byId("extent").addEventListener("input", inputsChanged);
byId("guide-button").addEventListener("click", () => byId("guide").showModal());
byId("close-guide").addEventListener("click", () => byId("guide").close());
byId("guide").addEventListener("click", e => { if (e.target === byId("guide")) byId("guide").close(); });
byId("close-photo").addEventListener("click", () => byId("source-photo").close());
byId("source-photo").addEventListener("close", () => byId("photo-large").removeAttribute("src"));
showExample();
connect();
