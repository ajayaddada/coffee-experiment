# When should a model question the recipe?

A small neurosymbolic AI experiment for a discussion about procedural error detection. A neural network reads five handwritten action cards. A symbolic decoder knows which coffee-making steps must come before others. It can either insist on a valid sequence or measure how much evidence it would have to discard to do so.

## Start with one missed error

Open **results/demo.html** in a browser. It works offline. Select **3 of 8** and **Missed order error**. Someone adds the grounds before placing the filter. Even with two ambiguous cards, the best reading that uses each action once recovers exactly what happened. The alert still stays quiet. The rule-breaking order beats the best valid order by 2.64 log-score units, short of the threshold of 3.26 for that model. This is seed 17, pair 6 in the included run.

The selectors show actual model outputs. For each visibility level, the page includes the first test example available for each outcome. Use the table below or the CSV for rates.

## Run it on a Mac or Linux laptop

Tested with Python 3.12. Unzip the project, open a terminal in the `step-order-lab` folder, then run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
python -m unittest -v
```

The handwriting dataset ships inside scikit-learn. After installing the packages, the experiment runs offline on a CPU. Each run writes a case viewer, a per-seed CSV, and a JSON summary in `results/`. The checked-in files contain the initial run.

To repeat the calibration experiment, run:

```bash
python experiment.py --calibration-width 5 --output results-width5
```

Compare the 5-column rows to `results/metrics.csv`. The reference output for this change is in `comparison/width5-calibration.csv`. Use `python experiment.py --help` to change the seeds, sample count, visibility, or validation false-alarm budget.

## What the model knows

| Digit on card | Action | Required earlier action(s) |
| --- | --- | --- |
| 0 | Place filter | None |
| 1 | Grind beans | None |
| 2 | Add grounds | Place filter and grind beans |
| 3 | Heat water | None |
| 4 | Pour water | Add grounds and heat water |

Heating water and grinding beans can occur in either order. Every run contains each card exactly once. Of the 120 possible orders, eight satisfy every rule. The simulator samples normal orders uniformly from those eight and error orders uniformly from the 28 that reverse exactly one direct prerequisite. The decoder considers **all 112** invalid orders when looking for a possible error.

A 64-input, 32-hidden-unit neural network learns digit labels from clean 8×8 images. Its five outputs at each time are the visual scores for the five actions. Three ways to read a sequence use progressively more information:

1. **Each card alone.** Take the most likely class at each time. Duplicate predictions are possible.
2. **One of each.** Find the highest-scoring order containing each action once. All 120 orders compete.
3. **Hard precedence rules.** Choose the highest-scoring one of the eight valid orders.

For an order, add the five log probabilities of observing its assigned actions at their respective times. The **conflict score** is the score of the best invalid order minus the score of the best valid order. A positive value favors a rule violation. A larger value gives stronger evidence. This is a difference between best explanations, in log-score units. It is uncalibrated as a probability.

To decide when to flag a run, sort scores on 400 *valid* validation runs per seed. Choose the cutoff that allows at most 5% of these runs to trigger an alert, with ties unflagged. In the main experiment the model sees three masked columns during calibration. Each seed uses its same fixed cutoff for all three test conditions.

## What happened

Three prespecified seeds (17, 29, 43) each contribute 400 valid runs and 400 matched runs with an injected order error per visibility condition. Each pair uses identical images and masks in a different order. The more severe condition changes the masking of the same test cases. Rates below pool counts over the three splits.

| Columns hidden at test | Columns hidden at calibration | Order errors flagged | Valid runs flagged |
| --- | --- | --- | --- |
| 0 of 8 | 3 of 8 | 1,199 / 1,200 (99.9%) | 0 / 1,200 (0.0%) |
| 3 of 8 | 3 of 8 | 1,047 / 1,200 (87.25%) | 55 / 1,200 (4.6%) |
| 5 of 8 | 3 of 8 | 541 / 1,200 (45.1%) | 12 / 1,200 (1.0%) |
| 5 of 8 | 5 of 8 | 835 / 1,200 (69.6%) | 70 / 1,200 (5.8%) |

As visibility fell, the alert fired less often on both genuine violations and valid runs. Recalibrating on harder **validation** images recovered 294 of the missed alerts in aggregate and added 58 false alarms on the same test runs. The 5% budget applies to validation. Test rates can exceed it. At five masked columns with the original calibration, recall varied from 30.0% to 60.25% across seeds.

At three masked columns, the step-level accuracy tells a different story.

| Decoder | Correct step labels on valid runs | Correct step labels on error runs |
| --- | --- | --- |
| Each card alone | 3,757 / 6,000 (62.6%) | 3,757 / 6,000 (62.6%) |
| One of each | 4,872 / 6,000 (81.2%) | 4,872 / 6,000 (81.2%) |
| Hard precedence rules | 5,559 / 6,000 (92.7%) | 2,541 / 6,000 (42.4%) |

Inspecting whether the hard decoder's output violates the rules would flag zero runs by construction. Checking which order wins *before enforcing legality* gives a meaningful baseline. At three hidden columns, flagging every positive conflict score identified 1,185 errors and raised 345 false alarms out of 1,200 of each. The calibrated cutoff traded some of those detections for fewer false alarms.

## What this experiment can establish

Each split uses 540 training, 180 validation, and 181 test handwriting images, stratified by digit and disjoint by image ID. Test sequences resample these images, and images can recur across seeds. The counts describe simulated runs. They cannot be interpreted as independent video recordings or as a writer-held-out evaluation. The recognizer sees clean training images. Test occlusion blanks a uniformly positioned contiguous vertical band in every card.

The coffee graph is hand-written, the action boundaries are given, and the recognizer sees numbered cards. Real video introduces uncertainty about the action itself, its boundaries, and whether it was visible at all. The pilot uses the full sequence offline and studies one reversed prerequisite. Exact enumeration is practical with five steps and scales factorially.

**Next experiment on CaptainCook4D.** Pick one recipe with annotated order errors and first check whether its step graph expresses each labeled violation. Use ground-truth step boundaries for a first pass. Then compare results using annotated step identities versus predicted identities, with separate recordings for calibration and testing. Report errors caught, false alarms on valid recordings, and how often the model abstains when a prerequisite is hard to see. Check correctly ordered runs that use different legal action orders. Fine-grained order mistakes inside a single annotated step may need action-level labels.

## Reading and data

- Rohith Peddi, Shivvrat Arya and colleagues, *CaptainCook4D: A Dataset for Understanding Errors in Procedural Activities*, NeurIPS 2024. Start with Section 4.1 on error recognition, Figure 15 on the pancake recipe's task graph, and the project's short order-error example. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f4a04396c2ed1342a5d8d05e94cb6101-Abstract-Datasets_and_Benchmarks_Track.html) · [Videos and annotations](https://captaincook4d.github.io/captain-cook/)
- Alessandro Flaborea and colleagues, *PREGO: Online Mistake Detection in PRocedural EGOcentric Videos*, CVPR 2024. Their online method compares a recognized action with the symbolic prediction of what should come next. They evaluate on Assembly101-O and Epic-tent-O. [Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Flaborea_PREGO_Online_Mistake_Detection_in_PRocedural_EGOcentric_Videos_CVPR_2024_paper.html)
- Luigi Seminara, Giovanni Maria Farinella and Antonino Furnari, *Differentiable Task Graph Learning*, NeurIPS 2024. A follow-up if you want to learn prerequisites from demonstrations. They evaluate learned graphs on CaptainCook4D and online mistake detection on separate datasets. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6d19163eaec3b0f0accbe462a0139466-Abstract-Conference.html)
- E. Alpaydin and C. Kaynak (1998), *Optical Recognition of Handwritten Digits*. The demo displays a small, scaled and partially masked subset distributed through scikit-learn. The source data is licensed CC BY 4.0. [UCI dataset](https://doi.org/10.24432/C50P49) · [License](https://creativecommons.org/licenses/by/4.0/) · [scikit-learn loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

The code and initial runs were prepared with OpenAI Codex for Ajay's independent exploration. All figures in this project come from the included experiment.
