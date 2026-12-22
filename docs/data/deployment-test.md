# Deployment test

Evaluation check 4: the same 20 requests are sent to the running service and to the notebook model, and the answers must be identical. The cases are in `tests/deploy/cases.json` and the test is `tests/deploy/test_deploy.py`.

| Target | Result |
|---|---|
| 100% identical outputs on the valid cases | Met on the Docker image: 14 of 14, probability equal to 6 decimals and the same recommendation |
| Invalid inputs rejected | Met on the Docker image: 6 of 6 rejected with status 422 and a message in words |
| Response under 1 s | Met on the Docker image: the slowest answer took 159 ms |
| The same on the Hugging Face Space | Not tested yet: the Space is created but runs nothing yet (see below) |

## How it was run

1. The image was built from the repository and started with `docker run --rm -p 7860:7860 rekrutin`.
2. `uv run pytest tests/deploy` sent every case to `http://localhost:7860`: 22 passed (the 20 cases and the 2 checks of the case file).
3. The "notebook model" is `models/model.pkl`, the pickle exported from the final run's `select-forest-final` run and checked to give exactly the same probabilities as registered version 1 in MLflow. The service answered with model version 1 and the same run id for every case.

The times are measured from the test computer to the container on the same computer, so they include the request itself.

## Valid cases

12 candidates taken from the test rows (6 hired and 6 not hired in the data), and 2 at the edges of every range. "Notebook model" and "Service" are the probability of being hired; the threshold is 0.37.

| Case | Input | Notebook model | Service | Recommendation | Same | Time |
|---|---|---|---|---|---|---|
| valid-01 | test row 0, actually hired | 0.945000 | 0.945000 | Recommended | yes | 146 ms |
| valid-02 | test row 3, actually not hired | 0.011457 | 0.011457 | Not recommended | yes | 99 ms |
| valid-03 | test row 12, actually hired | 0.740000 | 0.740000 | Recommended | yes | 112 ms |
| valid-04 | test row 18, actually not hired | 0.033833 | 0.033833 | Not recommended | yes | 104 ms |
| valid-05 | test row 28, actually not hired | 0.175556 | 0.175556 | Not recommended | yes | 113 ms |
| valid-06 | test row 37, actually hired | 0.511032 | 0.511032 | Recommended | yes | 113 ms |
| valid-07 | test row 38, actually hired | 0.465000 | 0.465000 | Recommended | yes | 114 ms |
| valid-08 | test row 48, actually not hired | 0.200000 | 0.200000 | Not recommended | yes | 157 ms |
| valid-09 | test row 53, actually hired | 0.869894 | 0.869894 | Recommended | yes | 149 ms |
| valid-10 | test row 56, actually not hired | 0.013308 | 0.013308 | Not recommended | yes | 136 ms |
| valid-11 | test row 67, actually not hired | 0.037213 | 0.037213 | Not recommended | yes | 144 ms |
| valid-12 | test row 92, actually hired | 0.889375 | 0.889375 | Recommended | yes | 137 ms |
| edge-lowest | the lowest value of every range and the first option of every list | 0.455000 | 0.455000 | Recommended | yes | 159 ms |
| edge-highest | the highest value of every range and the last option of every list | 0.930000 | 0.930000 | Recommended | yes | 140 ms |

The model agrees with the actual decision on all 12 test rows; on the whole test set it does so for 205 of 225 candidates. The closest calls are rows 37 and 38, both hired in the data, with probabilities of 0.511 and 0.465 above the threshold of 0.37. The lowest-edge candidate, with every score at 0, is still recommended (0.455). Its explanation names a personality score of 0 as the factor that raises the probability most, followed by the Aggressive strategy. A candidate with every value at its minimum hardly appears in the training data, and a tree model's answer there follows the nearest training rows rather than a sensible rule. This is a limit to report, not a failure of the deployment test: the service gives exactly the notebook model's answer.

## Invalid cases

| Case | What is wrong | Status | Message from the service | Time |
|---|---|---|---|---|
| invalid-missing-field | age is left out | 422 | Age is missing. Enter a whole number from 20 to 50 years. | 10 ms |
| invalid-above-maximum | interviewScore is above its maximum of 100 | 422 | Interview score is too high. Enter a whole number from 0 to 100. | 9 ms |
| invalid-negative-value | experienceYears is negative | 422 | Years of experience is too low. Enter a whole number from 0 to 15 years. | 10 ms |
| invalid-wrong-category | recruitmentStrategy is not one of 1, 2 or 3 | 422 | Recruitment strategy is not one of the allowed options. Choose one of 1 (Aggressive), 2 (Moderate), 3 (Conservative). | 10 ms |
| invalid-text-for-number | skillScore is text instead of a number | 422 | Skill score must be a whole number. Enter a whole number from 0 to 100. | 9 ms |
| invalid-extra-field | a name field is added, which RekrutIn never accepts | 422 | name is not one of the candidate's details. Remove it. | 9 ms |

## Hugging Face Space

The Space exists but is not running RekrutIn yet: it was created with the Gradio SDK and no files have been uploaded, so it reports that it has no app file. It is also private, so the test can only reach it with a token. To test it:

1. Upload the files with the commands in the README section "Run it on Hugging Face". The Space README sets the Docker SDK and port 7860.
2. Wait until the Space shows "Running", then run the cases against it:

   ```bash
   REKRUTIN_URL=https://<account>-<space>.hf.space uv run pytest tests/deploy
   ```

   A private Space answers only with a token; make it public for the demo, or test it while logged in.
3. Add the result to the table above.
