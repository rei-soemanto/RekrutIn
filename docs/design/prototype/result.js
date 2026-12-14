import { CANDIDATE, GROUPS, RESULT, element, forget, isNumeric, loadFeatures, number, options, recall, warning } from "./shared.js";

const FORM_PAGE = "index.html";

const DIRECTIONS = {
  raises: ["↑", "menaikkan peluang"],
  lowers: ["↓", "menurunkan peluang"],
  none: ["–", "tidak mengubah peluang"],
};

const BUTTON =
  "inline-grid min-h-11 cursor-pointer place-items-center border border-black px-6 font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-black";

const page = document.querySelector("#result");

function formLink(text, look, onClick = () => {}) {
  const link = element("a", { href: FORM_PAGE, class: `${BUTTON} ${look}` }, text);
  link.addEventListener("click", onClick);
  return link;
}

function shown(feature, value) {
  if (!isNumeric(feature)) return feature.categories.find((item) => item.value === value)?.label ?? number(value);
  const choice = options(feature)?.find((item) => item.value === value);
  return choice?.text ?? `${number(value)}${feature.unit ? ` ${feature.unit}` : ""}`;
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

function reason(feature, { label, value, direction }) {
  const [icon, words] = DIRECTIONS[direction];
  return element(
    "li",
    { class: "border-t border-neutral-300 py-3" },
    element(
      "div",
      { class: "flex justify-between gap-4" },
      element("span", { class: "font-semibold" }, label),
      element("span", { class: "text-right" }, shown(feature, value)),
    ),
    element("p", { class: "text-sm text-neutral-600" }, `${icon} ${words}`),
  );
}

function entered(features, candidate) {
  const rows = GROUPS.flatMap(([, keys]) => keys).map((key) =>
    element(
      "div",
      { class: "flex justify-between gap-4 border-t border-neutral-300 py-2" },
      element("dt", { class: "text-neutral-600" }, features.get(key).label),
      element("dd", { class: "text-right" }, shown(features.get(key), candidate[key])),
    ),
  );
  return element("dl", { class: "mt-3 text-sm" }, ...rows);
}

function showResult(features, candidate, result) {
  const { probability, threshold, topFeatures, note, model } = result;
  const hired = result.label === "hired";
  const side = { 1: "di atas", 0: "sama dengan", [-1]: "di bawah" }[Math.sign(probability - threshold)];
  const digits = probability !== threshold && number(probability, 2) === number(threshold, 2) ? 4 : 2;
  page.replaceChildren(
    element(
      "p",
      { class: "mb-8 border border-dashed border-black p-3 text-sm font-semibold" },
      "Contoh tampilan. Hasil ini tidak dihitung dari isian Anda.",
    ),
    element("p", { class: "text-neutral-600" }, "Rekomendasi"),
    element(
      "h1",
      { class: "mt-1 text-4xl font-bold sm:text-5xl" },
      hired ? "Direkomendasikan" : "Tidak direkomendasikan",
    ),
    element(
      "p",
      { class: "mt-4" },
      `Peluang diterima ${number(probability, digits)}, ${side} ambang ${number(threshold, digits)}.`,
    ),
    probabilityBar(probability, threshold),
    element("h2", { class: "mt-10 mb-3 text-lg font-bold" }, "Tiga faktor terbesar"),
    element("ul", {}, ...topFeatures.map((item) => reason(features.get(item.feature), item))),
    element("p", { class: "border-y border-black py-4 text-sm" }, note),
    element(
      "div",
      { class: "mt-8 flex flex-wrap gap-3" },
      formLink("Ubah data", "bg-black text-white hover:bg-neutral-800"),
      formLink("Kandidat baru", "bg-white text-black hover:bg-neutral-100", () => forget(CANDIDATE, RESULT)),
    ),
    element("h2", { class: "mt-10 text-lg font-bold" }, "Data yang diisi"),
    entered(features, candidate),
    element(
      "p",
      { class: "mt-6 text-xs text-neutral-600" },
      `Model v${model.version} · ${model.algorithm} · run ${model.runId.slice(0, 7)}`,
    ),
  );
}

function showMessage(title, advice) {
  page.replaceChildren(
    element("h1", { class: "text-3xl font-bold" }, ...title),
    element("p", { class: "mt-3 mb-6 text-neutral-600" }, advice),
    formLink("Isi data kandidat", "bg-black text-white hover:bg-neutral-800"),
  );
}

try {
  const candidate = recall(CANDIDATE);
  const result = recall(RESULT);
  if (candidate && result) showResult(await loadFeatures(), candidate, result);
  else showMessage(["Belum ada hasil"], "Isi data kandidat dulu, lalu tekan Prediksi.");
} catch {
  showMessage(warning("Hasil gagal ditampilkan"), "Kembali ke formulir lalu tekan Prediksi lagi.");
}
