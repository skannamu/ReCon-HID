# ReCon-HID: defender-guided attack-policy evolution for HID injection detectors

This repository accompanies the manuscript "ReCon-HID: Defender-Guided Attack-Policy Evolution for Modular
Hardening of HID Injection Detectors" by J.S. Jang (Incheon National University). It contains:

- the code for the evolution loop, the attack-set generators, the attackers and all analyses;
- the frozen confirmatory protocols, with git tags and OpenTimestamps receipts;
- the aggregated result tables behind the numbers in the paper.

It does not contain keystroke data of the ten participants, trained detectors, generated training banks or copies
of public datasets (see [What is not included](#what-is-not-included)).

![ReCon-HID framework: source loop and target training](docs/framework.png)

## Highlights
- Defender feedback evolves raw-event HID injection policies into training banks
- In the generator's space, guided parents cut transfer evasion (13-17% vs 24-37%)
- Injector timing tuned to human speed evades every detector in most sessions
- Frozen test: held-out generator families overstate generalisation (pAUC 97 vs 67-69)
- Human-like timing and 4-12 false alarms per hour bound timing-only detection

## Layout
| Path | Contents |
|---|---|
| `vendor/n10_03_code/src` | Feature pipeline, raw-event generator and Study 1 source loop (byte-identical copy of the original source; hashes in `vendor/VENDOR_SHA256SUMS.txt`) |
| `transfer/` | Training and scoring of the target detectors (RF, XGBoost, MLP) on a training bank |
| `b/`, `b0/`, `b8/`, `analysis/` | Study 1 bank specifications, normal-data rule, out-of-fold thresholds, statistics |
| `d1/`, `d2/`, `d3/` | Study 1 confirmatory attack set, external normal data, confirmatory scoring and analysis |
| `d4/`, `loop2/`, `r5/`, `r6/`, `r7/` | Study 2 confirmatory attack set (A_conf2), loop with replaceable sources and the extended policy space, pilot, full run, confirmatory scoring and analysis |
| `e/`, `r8/` | Query-adaptive, zero-query transfer and human-timing attackers |
| `f/` | Physical HID sessions |
| `r1/`, `r1b/`, `r1c/` | Operational metrics (false alarms per hour, operating curves, per-user thresholds) |
| `r2/` | Detectors that need no attack data |
| `r3/` | Aalto data roles and preparation |
| `r9/`, `prox/`, `c2/` | Summaries and supplementary analyses |
| `r10/` | Pre-submission analyses: outside-optimiser attacker (E4), simple timing rules, statistical decompositions |
| `r9b/` | R9b reruns with score saving and their analyses (matched FPR, corpus null, tool dose); verbatim copies of the scripts that produced the published R9B results |
| `r11/` | Second pre-submission analyses: loop with an injector-tool family, layered detectors under E4, false-alarm intervals |
| `r12/` | Physical schedule replay (post hoc, design frozen before collection): E4 distribution recovery, replay kit builder, intake of the lab bundle, digital twins, scoring and analysis |
| `protocols/` | Frozen designs and protocols, model hash lists, freeze tools |
| `results/` | Aggregated result tables (participant- and split-level; no window-level data) |

Result directories follow the paper:
- Study 1: `B_MAIN`, `A4_SEEDS`, `B8_OOF`, `D3_CONF`.
- Attackers: `E1*`, `E2`, `R9_R8_SUMMARY`, `R9B_MATCHED`.
- Physical sessions: `F_PHYS`, `R8_FPHYS`.
- Study 2: `R5_PILOT`, `R6_MAIN`, `R7_CONF2`, `R7_ACONF2`.
- Tool timing: `R9_TOOL_DOSE`, `R9B_TOOL_SESSIONS`.
- Corpus null: `R9B_CORPUS_NULL`.
- Operational metrics: `R1_*`.
- Detectors without attack data: `R2_*`.
- Pre-submission analyses: `R10_E4` (outside optimiser), `R10_RULES*` (timing rules), `R10_STATS`, `R10_PRESUB`, `R10_PERSIST_*` (longer alarm rules), `R11_TOOL` (tool-covered loop and layered detectors under E4, ten designated splits), `R11_X8` (false-alarm intervals, 0.1% operating point), `R11_X9` (two-level bootstrap, inference cost).
- Physical schedule replay: `R12` (commanded schedules in `R12/KIT`, device-sent and host-captured key times of the 68 sessions in `R12/INTAKE`, timing fidelity, detection, evasion and decision-rule verdicts; letters a-z typed by the device, no participant data).

`results/MANIFEST_SHA256.json` lists the SHA-256 of every result file.

## Frozen protocols
| File | Role | SHA-256 | Anchor |
|---|---|---|---|
| `protocols/CONFIRMATORY_PROTOCOL_V1.json` | Study 1 confirmatory protocol (D0) | `f1956ac6dc739bda1f3a77d3ec8af8b10a81a521afd9c0dd4799f6ada1e4239a` | git tag `D0_FROZEN_V1` |
| `protocols/R0_DESIGN_V1.json` | Study 2 design: A_conf2 generators, seed commitment, data roles, pilot rule | `853fb38ad4d947c388b7d2ebef3ccda3cd8b5da1a9f39e38db0021de3b39b5c6` | git tag `R0_DESIGN_FROZEN`; OpenTimestamps, Bitcoin block 978,171 |
| `protocols/CONFIRMATORY_PROTOCOL_V2.json` | Study 2 confirmatory protocol (D0-v2) | `c8a3810d3c3418627023a6f97cf7768a25ea01ba1223376ca1119beba9836caa` | git tag `D0V2_FROZEN`; OpenTimestamps, Bitcoin block 978,176 |

The adaptive-attacker protocol (`protocols/E_PROTOCOL_V1.json`) is tagged `E_FROZEN_V1`.
The git history is kept as it was during the study. Every run receipt records the commit it ran on.
Git dates are set by the author's machine and are not independent evidence. The Study 2 design and protocol are
therefore also anchored in the Bitcoin blockchain.

To check the protocols:
```
sha256sum protocols/CONFIRMATORY_PROTOCOL_V1.json protocols/R0_DESIGN_V1.json protocols/CONFIRMATORY_PROTOCOL_V2.json
git log --oneline --decorate D0_FROZEN_V1~1..D0V2_FROZEN   # order of the freezes and of the work between them
ots verify protocols/R0_DESIGN_V1.json.ots                 # needs opentimestamps-client and a Bitcoin block-header source
ots verify protocols/CONFIRMATORY_PROTOCOL_V2.json.ots
```

## Data
- **N10 normal typing** (ten participants, 74 sessions) is not distributed. The participants consented to research use,
  not to redistribution, and keystroke timing is biometric.
- **Aalto 136M keystrokes** (Dhakal et al., CHI 2018): non-commercial research use with attribution. Obtain it from the
  authors' site.
- **SBU keystroke prosody** (Banerjee et al., EMNLP 2014): citation requested, no redistribution licence. Obtain it from
  the project page.
- **González et al. synthetic forgeries** (Mendeley Data, doi:10.17632/mzm86rcxxd.2): CC BY-NC 3.0. Obtain it from
  Mendeley Data.

## What is not included
- **Participant recordings and window data.** See above.
- **Trained detectors and generated training banks.** The study produced about 4,900 RF, XGBoost and MLP models, and
  they are not distributed:
  - The tree split thresholds are derived from the participants' normalised typing features.
  - The Study 2 banks sample inter-key intervals and hold times directly from the participants' training data
    (`n10_empirical` in `loop2/human_gen.py`) and from Aalto users.
  - The SHA-256 hashes of the models used in the confirmatory tests are in `protocols/D0_MODEL_SHA256.json` and
    `protocols/D0V2_MODEL_SHA256.json`.
- **Generated attack sets.** They can be regenerated from the code and the seeds recorded in the protocols and run
  receipts. The A_conf2 master seed is committed by its SHA-256 in `protocols/R0_DESIGN_V1.json`. The seed itself is
  available from the author on request after publication.

## Running
Data and output paths are absolute constants for the original server. Adapt them to your environment:
- `transfer/runner.py`: `BASE`, `V2_OUT_ROOT`, `NORMAL_ROOT`.
- `d1/*`, `d4/sbu_common.py`, `r3/aalto_prep.py`: external dataset roots.
- Scripts that set `CODE_ROOT` or insert the repository path into `sys.path`: the repository location.
- `run_env.sh`: Python interpreter and `PYTHONPATH`.

The typical order is:
1. `transfer/run_all_splits.sh` (targets per bank).
2. `d1/generate_conf.py`, `d3/score_conf.py` and `d3/analyze_conf.py` (Study 1 confirmatory test).
3. `loop2/loop.py` (Study 2 loop).
4. `r6/run_r6.sh` (full run).
5. `r7/freeze_d0v2.py`, then `d4/generate_conf2.py`, `r7/score_conf2.py` and `r7/analyze_conf2.py` (Study 2 confirmatory test).
6. `r8/` (attackers) and `r9*/` (summaries).

Software: Python 3.10, NumPy 2.2, scikit-learn 1.7.2, XGBoost 3.2.0, PyTorch 2.6.0. `requirements.lock` lists the
full environment.

## Licence
- Code: MIT (`LICENSE`).
- Result tables in `results/`: CC BY 4.0 (`results/LICENSE.md`).
- The public datasets are not included and remain under their own terms.

## Citation
Please cite the article once it is published. Until then, cite this repository (`CITATION.cff`).
