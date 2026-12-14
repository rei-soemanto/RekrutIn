import { CANDIDATE, GROUPS, RESULT, element, forget, loadFeatures, number, options, readJson, recall, remember, warning } from "./shared.js";

const EXAMPLE_URL = "example-response.json";
const RESULT_PAGE = "result.html";

const CONTROL =
  "mt-2 block min-h-11 w-full border border-black bg-white px-3 text-base focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-black aria-invalid:border-4";

const form = document.querySelector("#candidate");
const problems = document.querySelector("#problems");
const predictButton = document.querySelector("#predict");

let features = new Map();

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
  const groups = GROUPS.map(([title, keys]) =>
    element(
      "fieldset",
      { class: "border-t border-black pt-5" },
      element("legend", { class: "float-left mb-5 w-full text-lg font-bold" }, title),
      element(
        "div",
        { class: "clear-both grid gap-x-6 sm:grid-cols-2" },
        ...keys.map((key) => buildField(features.get(key))),
      ),
    ),
  );
  document.querySelector("#groups").replaceChildren(...groups);
}

function fillForm(candidate) {
  for (const [key, value] of Object.entries(candidate ?? {})) {
    if (features.has(key)) form.elements[key].value = value;
  }
}

function readForm() {
  return Object.fromEntries([...features.keys()].map((key) => [key, Number(form.elements[key].value)]));
}

function showAlert(title, ...details) {
  problems.hidden = false;
  problems.replaceChildren(element("p", { class: "font-bold" }, ...warning(title)), ...details);
  problems.focus();
}

function showFailure(title, advice) {
  showAlert(title, element("p", { class: "mt-2 text-sm" }, advice));
}

function showProblems(found) {
  const links = found.map(([feature, message]) => {
    const link = element("a", { href: `#${feature.key}`, class: "underline underline-offset-2" }, message);
    link.addEventListener("click", (event) => {
      event.preventDefault();
      form.elements[feature.key].focus();
    });
    return element("li", {}, link);
  });
  showAlert(
    `Ada ${found.length} isian yang perlu diperbaiki`,
    element("ul", { class: "mt-3 grid list-disc gap-2 pl-5 text-sm" }, ...links),
  );
}

async function requestPrediction(candidate) {
  const example = await readJson(EXAMPLE_URL);
  const topFeatures = example.topFeatures.map((item) => ({ ...item, value: candidate[item.feature] }));
  return { ...example, topFeatures };
}

async function predict() {
  predictButton.disabled = true;
  predictButton.textContent = "Memprediksi…";
  try {
    const candidate = readForm();
    forget(RESULT);
    remember(CANDIDATE, candidate);
    remember(RESULT, await requestPrediction(candidate));
    location.assign(RESULT_PAGE);
  } catch {
    showFailure("Prediksi gagal", "Server tidak menjawab. Tunggu sebentar lalu tekan Prediksi lagi.");
  } finally {
    predictButton.disabled = false;
    predictButton.textContent = "Prediksi";
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const found = [...features.values()]
    .map((feature) => [feature, check(feature)])
    .filter(([, message]) => message);
  if (found.length) return showProblems(found);
  problems.hidden = true;
  predict();
});

form.addEventListener("reset", () => {
  forget(CANDIDATE, RESULT);
  problems.hidden = true;
  for (const key of features.keys()) {
    form.elements[key].removeAttribute("aria-invalid");
    document.querySelector(`#${key}-error`).hidden = true;
  }
});

try {
  features = await loadFeatures();
  buildForm();
  fillForm(recall(CANDIDATE));
} catch {
  predictButton.disabled = true;
  showFailure("Formulir gagal dimuat", "Muat ulang halaman ini. Jika masih gagal, periksa apakah server sudah berjalan.");
}
