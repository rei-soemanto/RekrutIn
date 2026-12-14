# Page design

RekrutIn has one page: a form on the left and the recommendation on the right. On a phone they are stacked. It is plain HTML with Tailwind CSS, in black and white.

## Try the prototype

From the repository root:

```bash
uv run python -m http.server 8080 --bind 127.0.0.1
```

Then open http://127.0.0.1:8080/docs/design/prototype/.

The form and its checks work. The recommendation is a fixed example and the page says so, because the prototype has no model behind it.

| Result | Invalid values | Phone |
|---|---|---|
| ![The form with an example recommendation](screenshots/result.png) | ![The form listing three values to correct](screenshots/errors.png) | ![The form on a phone](screenshots/phone.png) |

## Rules

1. **Black and white only.** Black text and lines on white, with grey for helper text and thin dividers. No other colours, gradients or shadows.
2. **The instruction comes before the field.** Above every field: its name, what to enter, and the values that are allowed.
3. **A dropdown for fixed values.** Categories, and whole numbers with at most five possible values, are dropdowns. Each option says what it means, such as "Agresif: merekrut cepat dan aktif mencari kandidat".
4. **A recommendation, not a verdict.** Both results look equally calm. The note that a person decides is always visible.
5. **Never by look alone.** An error has a thick border, a mark and a sentence. A result has a symbol and words.

## Handling wrong values

The names, instructions, limits and options all come from `shared/features.json`, so the page checks the same limits as the API.

| When | What the page does |
|---|---|
| A field is left with a wrong value | Shows the message under that field |
| A wrong value is being corrected | Updates the message while typing |
| Prediksi is pressed with wrong values | Lists every problem at the top with a link to each field, and sends nothing |
| The server does not answer | Says so in the result panel; the form keeps its values |
| The form cannot be loaded | Says so and disables Prediksi |

| Problem | Message |
|---|---|
| Empty | Usia belum diisi. Isi angka bulat dari 20 sampai 50 tahun. |
| Too low | Usia terlalu kecil. Isi angka bulat dari 20 sampai 50 tahun. |
| Too high | Skor wawancara terlalu besar. Isi angka bulat dari 0 sampai 100. |
| Not a whole number | Usia harus angka bulat, tanpa koma. Isi angka bulat dari 20 sampai 50 tahun. |
| Not a number | Usia harus berupa angka. Isi angka bulat dari 20 sampai 50 tahun. |
| Nothing chosen | Tingkat pendidikan belum dipilih. Pilih salah satu dari daftar. |

| Field | Allowed values |
|---|---|
| Usia | 20 to 50, whole years |
| Jenis kelamin | Two options |
| Tingkat pendidikan | Four options |
| Lama pengalaman | 0 to 15, whole years |
| Jumlah perusahaan sebelumnya | 1 to 5 |
| Jarak ke perusahaan | 1 to 51 km, decimals allowed |
| Skor wawancara, keterampilan, kepribadian | 0 to 100, whole numbers |
| Strategi rekrutmen | Three options |

The Kaggle data card names the recruitment strategies but does not define them. The short explanations in the dropdown are ours and describe the everyday meaning of each word.

## Tailwind

`prototype/vendor/tailwind-4.3.5.js` is the official browser build of Tailwind CSS (MIT licence). It is kept in the repository so the page works without an internet connection and needs no build step.
