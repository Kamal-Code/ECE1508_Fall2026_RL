# Path Grouping for Timing Repair with Deep RL

This project contains three Colab notebooks. The main one is `RL_ECE1508_Project.ipynb`. It trains, evaluates, and plots the 3 policies that split failing timing paths into four priority groups for OpenROAD's `repair_timing`. The second one is `Imitation_learning.ipynb`, which implements a behaviour cloning imitation that was requested during the class presentation. And lastly `RL_Graphs.ipynb` outputs the plots and results that were used during the presentation and final report.
Built for ECE 1508 Reinforcement Learning. The project compares two learned agents against a slack-sorted rule, with every grouping applied in a real OpenROAD run on the tinyRocket core.

## Project Overview

A chip has paths that miss their timing deadline. `repair_timing` fixes them, but by default it works on all of them at once. Tool optimization resource are spread out equally despite of their negative slack value. The `group_path` command splits the paths into groups and the tool repairs one group at a time.
We give an agent the 1,993 failing paths one at a time in random order and it picks a group for each. It chooses before it knows what paths are still coming, so it can hold a scarce critical slot back for a worse path later. This cannot be done with a sorting rule. The 2 agents and the teacher were evaluated on the same way and same path list on one OpenROAD run.

| Label   | Script                  | Policy                    | Seeds | Training                    |
|---------|-------------------------|---------------------------|-------|-----------------------------|
| Teacher | `1_baseline_teacher.py` | slack-sorted, fixed cuts  | none  | none, deterministic         |
| DQN     | `2_dqn.py`              | Double DQN, ReLU, 2x128   | 42, 7 | 20 BC epochs + 400 episodes |
| PPO     | `3_ppo.py`              | actor-critic, tanh, 2x128 | 42, 7 | 20 BC epochs + 400 episodes |

## Repository Structure

The main notebook is one file. The first half is `%%writefile` cells that write 8 standalone `.py` scripts to Drive, and the second half runs them in order. Nothing is defined in the notebook itself except `run_py`, a subprocess that streams output and prints a heartbeat so Colab does not look frozen during the long steps. The other two are single cell each that run after the main one has completed running. 

- Setup cell: mounts Drive, `cd`s to `DRIVE_DIR`, and defines `run_py`.
- Write cells: `2_dqn.py`, `3_ppo.py`, `5_seeds.py`, `4_compare.py`, `1_baseline_teacher.py`, `smoke_test.py`, `6_results.py`, `7_eval_plots.py`.
- Run cells, Steps 2 to 5 and the three at the end: smoke test, teacher, both agents across both seeds, the comparison, the table, and the plots.

Everything is saved under `/content/drive/MyDrive/ECE1508_ALL_RL/`. `cache_tinyRocket_1.05/` contains the OpenROAD dbs, logs, group Tcl and training checkpoints. `results/` holds the per-method JSON and the CSVs. The plots are saved in `figures/`, `figures/eval/`, and `figures_stages/`.
The write cells and the run cells are independent, so you can re-run a single `%%writefile` cell after editing it and then re-run only the step that uses it.

## The Scripts

**smoke_test**
Summary: The real scripts would start the OpenROAD download, so they cannot be imported. This script takes out only the python part and checks it. It runs first, so a typo fails in seconds instead of after an hour of training.
Input: The script files in `DRIVE_DIR`.
Output: Pass or fail on the console. Checks the constants the report quotes, `SEEDS == [42, 7]`, `BC_EPOCHS == 20`, `KL_BETA == 0.05`.

**1_baseline_teacher**
Summary: The script downloads the pinned OpenROAD build, runs tinyRocket, and saves the dbs and the path list. Then it sorts the paths by slack and caps them at fixed counts. Four buckets are generated; worst 40 go to critical, next 100 to high, next 300 to medium, and the remaining 1,553 to low. Any input order gives the same groups. It also runs three extra groupings through the tool for comparison: no grouping, no grouping repeated four times, and the teacher's grouping in reverse order to check whether repair order matters.
Input: The tinyRocket design at a 1.05 ns clock. First run takes about 50 minutes.
Output: `tinyRocket_prects.db`, `tinyRocket_cts.db`, `tinyRocket_endpoints.csv`, `tinyRocket_paths.rpt`, plus `baseline_tinyRocket_seed42.json` and `groups_baseline.tcl`.

**2_dqn**
Summary: The Double DQN agent also holds the shared parts with PPO method; the OpenROAD download, the Tcl templates, the feature builder, the Gymnasium environment, and the numpy surrogate that gives the training reward. It first use the teacher's method for 20 epochs. Then it fine-tunes for 400 episodes. the model is allow to explore without going too far away from the teacher's baseline
Input: The path CSV and feature cache from the teacher step.
Output: `dqn_tinyRocket_seed{N}.json` with the full `policy_meta`, the kept checkpoint, and `groups_dqn.tcl`.

**3_ppo**
Summary: The PPO agent, with a shared trunk, an actor head, and a critic head. Behaviour copying only trains the actor, so the critic starts out untrained. It is warmed up first on 10 rollouts of the copied policy, then fitted by least-squares, then 20 Adam epochs. The trunk and the actor are not updated at the beginning. Without this the critic will cause a big error on its first update. That error would go back and damages the actor just set up with teacher's behavior.
Input: The same cache as DQN, plus the cloned network as a frozen KL anchor.
Output: `ppo_tinyRocket_seed{N}.json`, the kept checkpoint, and `groups_ppo.tcl`.

**5_seeds**
Summary: Runs 2_dqn.py and 3_ppo.py once per seed. Setting ECE1508_SEED for each one, then collects the final numbers. The baseline is deterministic, so it is not re-run. 
Input: The scripts and whatever results already exist. Finished seeds are skipped, so re-running after a disconnect picks up where it stopped.
Output: The four agent JSONs and `results/seed_summary_tinyRocket.json`.

**4_compare**
Summary: Applies every grouping in a real OpenROAD run at three insertion points, pre-CTS, post-CTS, and post-GRT, and builds the comparison figures. The reported timing numbers come from here.
Input: The `groups_*.tcl` files and the cached dbs.
Output: Per-arm logs, `stage_matrix.json` and its CSV, and the plots in `figures_stages/`.

**6_results**
Summary: Writes the headline table from the arm results and the stage matrix.
Input: The per-method result JSONs and the arm caches.
Output: `results/RESULTS_v4_teacher_baseline.csv`, printed by the notebook cell that runs it.

**7_eval_plots**
Summary: Generate related evaluation per agent. Reads the saved logs, so no model is loaded and no tool is run. The notebook displays five of the PNGs.
Input: The `policy_meta` block inside each result JSON.
Output: Reward, loss, greedy score, BC accuracy, and teacher agreement plots in `figures/eval/`, plus epsilon and Q-values for DQN and the two losses for PPO.

## The Other Two Notebooks

**Imitation_learning.ipynb**
Summary: Just behaviour cloning, no RL involved. It reads `3_ppo.py` to mimic the setup for the network, teacher and seeds. It copies the teacher for 20 epochs, and like the agents it then measures that grouping in OpenROAD. So BC vs RL is with and without the fine tuning.
Input: A finished run in `DRIVE_DIR`.
Output: `results/bc_tinyRocket_seed{N}.json` and `imitation_results/`.

**RL_Graphs.ipynb**
Summary: Redraws the plots and figures for the slides and the report. Reads the already saved logs and JSONs to get the results. It also scores each grouping again with `simulate()` from `2_dqn.py` and prints it next to the real TNS.
Input: `cache_tinyRocket_1.05/` and `results/`.
Output: Four PNGs in `ppt_charts/`.

## Running the Notebook

Open it in Colab, run the setup cell to mount Drive, run every `%%writefile` cell once, then run Steps 2 to 5 and the three cells at the end in order. No GPU is needed. Run `Imitation_learning.ipynb` and `RL_Graphs.ipynb` afterwards to generate the imitation charts and results.
Re-running is safe at every step. The design cache, the per-seed result JSONs, and the OpenROAD arm caches are all checked before work starts, and training checkpoints save every 25 episodes, so a dropped Colab session is not a lost run. Budget roughly 45 minutes per seed for PPO, and 2 hours per seed for DQN, plus a few minutes for each OpenROAD evaluation.
The setup cell refuses to start if `cache_tinyRocket_1.05/calibrated_reward.json` is already in the folder, because this run has to go without reward calibration. If you hit that, use an empty folder.
`ECE1508_SEED` picks the seed and `5_seeds.py` sets it for you. `ECE1508_BC_EPOCHS` and `ECE1508_KL_BETA` override the cloning epochs and the KL weight. `ECE1508_OUT` is ignored here since the scripts hard-set the Drive path under Colab, but it matters if you run one outside the notebook: scripts 1 to 4 fall back to `./ece1508_out` while 5, 6, and 7 fall back to the Drive path, so a standalone later script will look somewhere the earlier ones never wrote.

## Results

Pre-CTS timing after repair, in nanoseconds, with the surrogate score each grouping earns during training.

|             | WNS    | TNS      | Surrogate |
|-------------|--------|----------|-----------|
| Start       | -1.610 | -1481.73 |           |
| No grouping | -1.538 | -1271.94 |           |
| Teacher     | -1.586 | -1170.54 | 84.9      |
| BC          | -1.586 | -1169.79 | 48.9      |
| DQN         | -1.586 | -1165.87 | 82.9      |
| PPO         | -1.586 | -1169.79 | 48.9      |

Grouping clearly helps on TNS, saved about 100 ns more than repairing everything at once, and the three groupings (+BC) land within 4.7 ns of each other with DQN marginally ahead. BC matches PPO which illustrates that PPO basically kept its starting point.
The surrogate does not agree with the tool. It scores PPO & BC 36 points below the other two, but the real run puts all within 4.7 ns. So we use it as a training signal only, never as a result. Its constants were picked by hand and never fitted to OpenROAD, and both agent JSONs record `reward_source: invented`.

The training loop worked and reflected by the reward going up and loss going down. DQN seed 7 at 82.9 against the teacher's 84.9, but no agent beat the teacher by more than noise on the real tool. The reward could be a big reason. The surrogate's constants were guessed and never fitted to OpenROAD. This is shown with the correlation score between surrogate score and real result score. The path assignment with higher surrogate score ended up with a worse real TNS. The agents never saw a real run during training due to time limitation. Majority of the gain came from paths it grouped exactly like the teacher since the model policy never did better than the teacher's model. Most of the win is due to the behavior replication from the teacher's model.


## Requirements

Google Colab with Google Drive. PyTorch, Gymnasium, NumPy, and Matplotlib, all preinstalled in Colab. No GPU, the networks are two hidden layers of 128.
OpenROAD is not installed by hand. `1_baseline_teacher.py` downloads a pinned build (`26Q4-3698-gd10e8f9c23`) on first run as well as the required libraries.

