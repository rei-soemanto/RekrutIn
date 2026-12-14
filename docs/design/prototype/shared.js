const FEATURES_URL = "/shared/features.json";
const MOST_OPTIONS_FROM_A_RANGE = 5;
const CANDIDATE = "rekrutin.candidate";
const RESULT = "rekrutin.result";

const SINGULAR = { years: "year", companies: "company" };

const GROUPS = [
  ["Candidate profile", ["age", "gender", "educationLevel"]],
  ["Experience", ["experienceYears", "previousCompanies", "distanceFromCompany"]],
  ["Assessment scores", ["interviewScore", "skillScore", "personalityScore"]],
  ["Recruitment", ["recruitmentStrategy"]],
];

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
  return value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits ?? 2 });
}

function measured(feature, value) {
  const unit = value === 1 ? (SINGULAR[feature.unit] ?? feature.unit) : feature.unit;
  return unit ? `${number(value)} ${unit}` : number(value);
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
    text: measured(feature, feature.min + step),
  }));
}

async function readJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} answered ${response.status}`);
  return response.json();
}

async function loadFeatures() {
  const { features } = await readJson(FEATURES_URL);
  return new Map(features.map((feature) => [feature.key, feature]));
}

function recall(name) {
  return JSON.parse(sessionStorage.getItem(name));
}

function remember(name, value) {
  sessionStorage.setItem(name, JSON.stringify(value));
}

function forget(...names) {
  names.forEach((name) => sessionStorage.removeItem(name));
}

export { CANDIDATE, GROUPS, RESULT, element, forget, isNumeric, loadFeatures, measured, number, options, readJson, recall, remember, warning };
