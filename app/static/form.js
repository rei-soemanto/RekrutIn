import { CANDIDATE, GROUPS, RESULT, element, forget, loadFeatures, number, options, recall, remember, warning } from "./shared.js";

const PREDICT_URL = "/predict";
const RESULT_PAGE = "result.html";

const CONTROL =
  "mt-2 block min-h-11 w-full border border-black bg-white px-3 text-base focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-black aria-invalid:border-4";

const form = document.querySelector("#candidate");
const problems = document.querySelector("#problems");
const predictButton = document.querySelector("#predict");

let features = new Map();

class Rejected extends Error {
  constructor(problems) {
    super("The server rejected the details");
    this.problems = problems;
  }
}

function allowed(feature) {
  const kind = feature.type === "integer" ? "whole number" : "number";
  const unit = feature.unit ? ` ${feature.unit}` : "";
  const decimals = feature.type === "float" ? ", decimals allowed" : "";
  return `${kind} from ${number(feature.min)} to ${number(feature.max)}${unit}${decimals}`;
}

function permitted(feature) {
  if (options(feature)) return "Choose one from the list.";
  const range = allowed(feature);
  return `${range[0].toUpperCase()}${range.slice(1)}.`;
}

function problemWith(feature, control) {
  const { validity } = control;
  if (options(feature)) {
    return validity.valueMissing ? `${feature.label} is not selected. Choose one from the list.` : "";
  }
  const advice = `Enter a ${allowed(feature)}.`;
  if (validity.badInput) return `${feature.label} must be a number. ${advice}`;
  if (validity.valueMissing) return `${feature.label} is empty. ${advice}`;
  if (validity.rangeUnderflow) return `${feature.label} is too low. ${advice}`;
  if (validity.rangeOverflow) return `${feature.label} is too high. ${advice}`;
  if (feature.type === "integer" && !Number.isInteger(control.valueAsNumber)) {
    return `${feature.label} must be a whole number, without decimals. ${advice}`;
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
  const placeholder = element("option", { value: "", disabled: "", selected: "" }, "Choose…");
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
    found.length === 1 ? "1 field needs correcting" : `${found.length} fields need correcting`,
    element("ul", { class: "mt-3 grid list-disc gap-2 pl-5 text-sm" }, ...links),
  );
}

async function requestPrediction(candidate) {
  const response = await fetch(PREDICT_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(candidate),
  });
  if (response.status === 422) throw new Rejected((await response.json()).errors ?? []);
  if (!response.ok) throw new Error(`${PREDICT_URL} answered ${response.status}`);
  return response.json();
}

function showRejected(problems) {
  const found = [];
  const others = [];
  for (const { field, message } of problems) {
    const feature = features.get(field);
    if (!feature) {
      others.push(message);
      continue;
    }
    const error = document.querySelector(`#${feature.key}-error`);
    error.hidden = false;
    error.replaceChildren(...warning(message));
    form.elements[feature.key].setAttribute("aria-invalid", "true");
    found.push([feature, message]);
  }
  if (found.length) return showProblems(found);
  showFailure("The details were not accepted", others.join(" ") || "Check the details, then press Predict again.");
}

async function predict() {
  predictButton.disabled = true;
  predictButton.textContent = "Predicting…";
  try {
    const candidate = readForm();
    forget(RESULT);
    remember(CANDIDATE, candidate);
    remember(RESULT, await requestPrediction(candidate));
    location.assign(RESULT_PAGE);
  } catch (error) {
    if (error instanceof Rejected) showRejected(error.problems);
    else showFailure("Prediction failed", "The server did not respond. Wait a moment, then press Predict again.");
  } finally {
    predictButton.disabled = false;
    predictButton.textContent = "Predict";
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
  showFailure("The form could not be loaded", "Reload this page. If it still fails, check that the server is running.");
}
