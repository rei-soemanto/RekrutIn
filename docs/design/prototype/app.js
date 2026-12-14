const FEATURES_URL = "/shared/features.json";
const EXAMPLE_URL = "example-response.json";
const MOST_OPTIONS_FROM_A_RANGE = 5;

const GROUPS = [
  ["Profil kandidat", ["age", "gender", "educationLevel"]],
  ["Pengalaman", ["experienceYears", "previousCompanies", "distanceFromCompany"]],
  ["Skor penilaian", ["interviewScore", "skillScore", "personalityScore"]],
  ["Rekrutmen", ["recruitmentStrategy"]],
];

const DIRECTIONS = {
  raises: ["↑", "menaikkan peluang"],
  lowers: ["↓", "menurunkan peluang"],
  none: ["–", "tidak mengubah peluang"],
};

const CONTROL =
  "mt-2 block min-h-11 w-full border border-black bg-white px-3 text-base focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-black aria-invalid:border-4";

const form = document.querySelector("#candidate");
const problems = document.querySelector("#problems");
const resultTitle = document.querySelector("#result-title");
const resultBody = document.querySelector("#result-body");
const predictButton = document.querySelector("#predict");

let features = [];

function element(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value !== null && value !== undefined) node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

function warning(text) {
  const mark = element(
    "span",
    { class: "mr-2 inline-grid size-5 place-items-center bg-black text-xs font-bold text-white", "aria-hidden": "true" },
    "!",
  );
  return [mark, text];
}

function number(value, digits) {
  return value.toLocaleString("id-ID", { minimumFractionDigits: digits, maximumFractionDigits: digits ?? 2 });
}

function isNumeric(feature) {
  return feature.type === "integer" || feature.type === "float";
}

function options(feature) {
  if (!isNumeric(feature)) {
    return feature.categories.map(({ value, label, description }) => ({
      value,
      text: description ? `${label}: ${description}` : label,
    }));
  }
  const count = feature.max - feature.min + 1;
  if (feature.type !== "integer" || count > MOST_OPTIONS_FROM_A_RANGE) return null;
  return Array.from({ length: count }, (_, step) => ({
    value: feature.min + step,
    text: `${feature.min + step} ${feature.unit ?? ""}`.trim(),
  }));
}

function allowed(feature) {
  const kind = feature.type === "integer" ? "angka bulat" : "angka (boleh desimal)";
  const unit = feature.unit ? ` ${feature.unit}` : "";
  return `${kind} dari ${number(feature.min)} sampai ${number(feature.max)}${unit}`;
}

function permitted(feature) {
  if (options(feature)) return "Pilih salah satu dari daftar.";
  const range = allowed(feature);
  return `${range[0].toUpperCase()}${range.slice(1)}.`;
}

function problemWith(feature, control) {
  const { validity } = control;
  if (options(feature)) {
    return validity.valueMissing ? `${feature.label} belum dipilih. Pilih salah satu dari daftar.` : "";
  }
  const advice = `Isi ${allowed(feature)}.`;
  if (validity.badInput) return `${feature.label} harus berupa angka. ${advice}`;
  if (validity.valueMissing) return `${feature.label} belum diisi. ${advice}`;
  if (validity.rangeUnderflow) return `${feature.label} terlalu kecil. ${advice}`;
  if (validity.rangeOverflow) return `${feature.label} terlalu besar. ${advice}`;
  if (feature.type === "integer" && !Number.isInteger(control.valueAsNumber)) {
    return `${feature.label} harus angka bulat, tanpa koma. ${advice}`;
  }
  return "";
}

function check(feature) {
  const control = form.elements[feature.key];
  const message = problemWith(feature, control);
  const error = document.querySelector(`#${feature.key}-error`);
  error.hidden = !message;
  error.replaceChildren(...(message ? warning(message) : []));
  if (message) control.setAttribute("aria-invalid", "true");
  else control.removeAttribute("aria-invalid");
  return message;
}

function buildControl(feature) {
  const shared = {
    id: feature.key,
    name: feature.key,
    class: CONTROL,
    required: "",
    "aria-describedby": `${feature.key}-hint ${feature.key}-error`,
  };
  const choices = options(feature);
  if (!choices) {
    return element("input", {
      ...shared,
      type: "number",
      inputmode: feature.type === "integer" ? "numeric" : "decimal",
      min: feature.min,
      max: feature.max,
      step: feature.step,
      autocomplete: "off",
    });
  }
  const placeholder = element("option", { value: "", disabled: "", selected: "" }, "Pilih…");
  const items = choices.map(({ value, text }) => element("option", { value }, text));
  return element("select", shared, placeholder, ...items);
}

function buildField(feature) {
  const wide = options(feature)?.some(({ text }) => text.length > 30);
  const control = buildControl(feature);
  control.addEventListener("blur", () => {
    if (control.value || control.validity.badInput) check(feature);
  });
  control.addEventListener("input", () => {
    if (control.hasAttribute("aria-invalid")) check(feature);
  });
  return element(
    "div",
    { class: `row-span-4 mb-6 grid grid-rows-subgrid ${wide ? "sm:col-span-2" : ""}` },
    element("label", { for: feature.key, class: "font-semibold" }, feature.label),
    element(
      "p",
      { id: `${feature.key}-hint`, class: "mt-1 text-sm text-neutral-600" },
      feature.hint,
      element("span", { class: "block" }, permitted(feature)),
    ),
    control,
    element("p", { id: `${feature.key}-error`, class: "mt-2 text-sm font-semibold", hidden: "" }),
  );
}

function buildForm() {
  const byKey = new Map(features.map((feature) => [feature.key, feature]));
  const groups = GROUPS.map(([title, keys]) =>
    element(
      "fieldset",
      { class: "border-t border-black pt-5" },
      element("legend", { class: "float-left mb-5 w-full text-lg font-bold" }, title),
      element(
        "div",
        { class: "clear-both grid gap-x-6 sm:grid-cols-2" },
        ...keys.map((key) => buildField(byKey.get(key))),
      ),
    ),
  );
  document.querySelector("#groups").replaceChildren(...groups);
}

function showProblems(found) {
  problems.hidden = found.length === 0;
  if (!found.length) return problems.replaceChildren();
  const links = found.map(([feature, message]) => {
    const link = element("a", { href: `#${feature.key}`, class: "underline underline-offset-2" }, message);
    link.addEventListener("click", (event) => {
      event.preventDefault();
      form.elements[feature.key].focus();
    });
    return element("li", {}, link);
  });
  problems.replaceChildren(
    element("p", { class: "font-bold" }, ...warning(`Ada ${found.length} isian yang perlu diperbaiki`)),
    element("ul", { class: "mt-3 grid list-disc gap-2 pl-5 text-sm" }, ...links),
  );
  problems.focus();
}

function showEmpty() {
  resultBody.replaceChildren(
    element("p", { class: "text-neutral-600" }, "Isi data kandidat lalu tekan Prediksi."),
  );
}

function showFailure(title, advice) {
  resultBody.replaceChildren(
    element(
      "div",
      { class: "border-2 border-black p-4", role: "alert" },
      element("p", { class: "font-bold" }, ...warning(title)),
      element("p", { class: "mt-1 text-sm" }, advice),
    ),
  );
}

function probabilityBar(probability, threshold) {
  return element(
    "div",
    { class: "relative mt-8 h-4 border border-black", "aria-hidden": "true" },
    element("div", { class: "h-full bg-black", style: `width: ${probability * 100}%` }),
    element("div", {
      class: "absolute -inset-y-2 w-1 -translate-x-1/2 border-x border-white bg-black outline outline-black",
      style: `left: ${threshold * 100}%`,
    }),
    element(
      "span",
      { class: "absolute -top-7 -translate-x-1/2 text-xs whitespace-nowrap", style: `left: ${threshold * 100}%` },
      `ambang ${number(threshold, 2)}`,
    ),
  );
}

function reason({ feature: key, label, value, direction }) {
  const feature = features.find((item) => item.key === key);
  const category = feature.categories?.find((item) => item.value === value);
  const [icon, words] = DIRECTIONS[direction];
  return element(
    "li",
    { class: "border-t border-neutral-300 py-3" },
    element(
      "div",
      { class: "flex justify-between gap-4" },
      element("span", { class: "font-semibold" }, label),
      element("span", { class: "text-right" }, category?.label ?? number(value)),
    ),
    element("p", { class: "text-sm text-neutral-600" }, `${icon} ${words}`),
  );
}

function showResult(response) {
  const hired = response.label === "hired";
  const badge = hired ? "bg-black text-white" : "bg-white text-black";
  const gap = Math.sign(response.probability - response.threshold);
  const side = { 1: "di atas", 0: "sama dengan", [-1]: "di bawah" }[gap];
  const verdict = hired ? "direkomendasikan" : "tidak direkomendasikan";
  const { version, algorithm, runId } = response.model;
  resultBody.replaceChildren(
    element(
      "p",
      { class: "border border-dashed border-black p-3 text-sm font-semibold" },
      "Contoh tampilan. Hasil ini tidak dihitung dari isian Anda.",
    ),
    element(
      "p",
      { class: `mt-5 inline-block border border-black px-3 py-1 text-sm font-semibold ${badge}` },
      hired ? "✓ Direkomendasikan" : "– Tidak direkomendasikan",
    ),
    element("p", { class: "mt-4 text-5xl font-bold tabular-nums" }, number(response.probability, 2)),
    element("p", { class: "text-sm text-neutral-600" }, "peluang diterima"),
    probabilityBar(response.probability, response.threshold),
    element(
      "p",
      { class: "mt-4 text-sm" },
      `Peluang ${number(response.probability, 2)} ${side} ambang ${number(response.threshold, 2)}, jadi kandidat ${verdict}.`,
    ),
    element("h3", { class: "mt-8 mb-3 font-bold" }, "Tiga faktor terbesar"),
    element("ul", {}, ...response.topFeatures.map(reason)),
    element("p", { class: "border-t border-black pt-4 text-sm" }, response.note),
    element(
      "p",
      { class: "mt-4 text-xs text-neutral-600" },
      `Model v${version} · ${algorithm} · run ${runId.slice(0, 7)}`,
    ),
  );
}

async function readJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} answered ${response.status}`);
  return response.json();
}

async function predict() {
  predictButton.disabled = true;
  predictButton.textContent = "Memprediksi…";
  try {
    showResult(await readJson(EXAMPLE_URL));
  } catch {
    showFailure("Prediksi gagal", "Server tidak menjawab. Tunggu sebentar lalu tekan Prediksi lagi.");
  } finally {
    predictButton.disabled = false;
    predictButton.textContent = "Prediksi";
    resultTitle.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const found = features.map((feature) => [feature, check(feature)]).filter(([, message]) => message);
  showProblems(found);
  if (found.length) showEmpty();
  else predict();
});

form.addEventListener("reset", () => {
  setTimeout(() => {
    for (const feature of features) {
      form.elements[feature.key].removeAttribute("aria-invalid");
      document.querySelector(`#${feature.key}-error`).hidden = true;
    }
    showProblems([]);
    showEmpty();
  });
});

try {
  ({ features } = await readJson(FEATURES_URL));
  buildForm();
  showEmpty();
} catch {
  predictButton.disabled = true;
  showFailure("Formulir gagal dimuat", "Muat ulang halaman ini. Jika masih gagal, periksa apakah server sudah berjalan.");
}
