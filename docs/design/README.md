# Page design

RekrutIn has two pages: a form for the candidate's data, and a page that shows only the result. They are plain HTML with Tailwind CSS, in black and white.

## Try the prototype

From the repository root:

```bash
uv run python -m http.server 8080 --bind 127.0.0.1
```

Then open http://127.0.0.1:8080/docs/design/prototype/.

The form and its checks work. The recommendation is a fixed example and the result page says so, because the prototype has no model behind it.

| Result | Invalid values | Phone |
|---|---|---|
| ![The result page with an example recommendation](screenshots/result.png) | ![The form listing three values to correct](screenshots/errors.png) | ![The result page on a phone](screenshots/phone.png) |

## From the form to the result

1. The recruiter fills in the form and presses Predict.
2. If every value is allowed and the server answers, the browser opens the result page. Otherwise it stays on the form and says what is wrong.
3. The result page shows, from top to bottom: the recommendation, the probability against the threshold, the three biggest factors, the note that a person decides, the data that was entered, and the model version.
4. "Edit details" goes back to the form with the values still filled in. "New candidate" opens an empty form.

The recommendation is one of two values, "Recommended" or "Not recommended", so it is the largest text on the page. The probability is smaller and explains where it came from.

The data moves between the pages in the browser tab's own session storage. It is never part of the page address, and "New candidate", "Reset" or closing the tab clears it.

## Rules

1. **Black and white only.** Black text and lines on white, with grey for helper text and thin dividers. No other colours, gradients or shadows.
2. **The instruction comes before the field.** Above every field: its name, what to enter, and the values that are allowed.
3. **A dropdown for fixed values.** Categories, and whole numbers with at most five possible values, are dropdowns. Each option says what it means, such as "Aggressive: hires quickly and actively looks for candidates".
4. **A recommendation, not a verdict.** Both results look equally calm. The note that a person decides is always visible.
5. **Never by look alone.** An error has a thick border, a mark and a sentence. A result is written in words.

## Handling wrong values

The names, instructions, limits and options all come from `shared/features.json`, so the page checks the same limits as the API.

| When | What the page does |
|---|---|
| A field is left with a wrong value | Shows the message under that field |
| A wrong value is being corrected | Updates the message while typing |
| Predict is pressed with wrong values | Lists every problem at the top with a link to each field, and sends nothing |
| The server does not answer | Says so above the form and stays there; the form keeps its values |
| The form cannot be loaded | Says so and disables Predict |
| The result page is opened without a result | Asks for the form to be filled in first, with a link to it |

| Problem | Message |
|---|---|
| Empty | Age is empty. Enter a whole number from 20 to 50 years. |
| Too low | Age is too low. Enter a whole number from 20 to 50 years. |
| Too high | Interview score is too high. Enter a whole number from 0 to 100. |
| Not a whole number | Age must be a whole number, without decimals. Enter a whole number from 20 to 50 years. |
| Not a number | Age must be a number. Enter a whole number from 20 to 50 years. |
| Nothing chosen | Education level is not selected. Choose one from the list. |

| Field | Allowed values |
|---|---|
| Age | 20 to 50, whole years |
| Gender | Two options |
| Education level | Four options |
| Years of experience | 0 to 15, whole years |
| Number of previous companies | 1 to 5 |
| Distance from company | 1 to 51 km, decimals allowed |
| Interview, skill and personality scores | 0 to 100, whole numbers |
| Recruitment strategy | Three options |

The Kaggle data card names the recruitment strategies but does not define them. The short explanations in the dropdown are ours and describe the everyday meaning of each word.

## Tailwind

`prototype/vendor/tailwind-4.3.5.js` is the official browser build of Tailwind CSS (MIT licence). It is kept in the repository so the page works without an internet connection and needs no build step.
