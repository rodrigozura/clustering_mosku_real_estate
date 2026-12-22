# Automatic local MLflow tracking

**Ready:** The three completed root notebooks contain automatic MLflow hooks.
The verified staged execution took 81.474 seconds and produced 55 native runs;
its executed notebooks are now published at the project root.

Run notebooks **01 → 02 → 03** from the `Parcial 3` project root. Their native
tracking hooks record the new execution automatically; the retrospective
importer is not needed. Tracking writes to the local `mlflow_clustering.db`
and `mlartifacts/`, without an external server or credentials.

**Observed:** 117 runs comprise 62 preserved retrospective runs and 55 native
runs. The native execution recorded 57 figures, and independent verification
reloaded the selected model and reproduced all 48,487 predictions.

## Quick path for reviewing a completed execution

1. Open the project root and select a compatible Python kernel that has MLflow
   and the notebook's numerical and plotting dependencies. The notebooks use
   project-relative paths and the shared `scripts/mlflow_tracking.py` helper.
2. Run `01_limpieza_eda.ipynb`, then `02_objetivos_preparacion.ipynb`, then
   `03_clustering_final.ipynb` in order. Each notebook owns its own stage run;
   the 03 summary and its configuration children do not depend on a shared
   cross-kernel active run.
3. Open **http://127.0.0.1:5000** on the machine running the local UI. If it is
   already running, leave it running; do not start a second server. In
   `current-physical-pipeline`, find the native stage runs and the 03 final
   summary. Logging itself does not require the UI to be running.

The existing environment was inspected locally: MLflow 3.17.0, scikit-learn
1.9.1, NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1, Matplotlib 3.11.2 and
ipykernel 7.4.0. These versions describe this machine, not the professor's
environment. If a dependency is missing, select or prepare a compatible kernel
with these project dependencies before running; no automatic dependency setup
or installation is performed by the notebooks.

## Model input contract — standardized columns only

The final model is the **already-fitted KMeans K=3 / seed 99**
representative, selected for interpretable size/age profiles. K=2 has a
stronger observed silhouette in the prior analysis; this is not a claim of a
universal optimum or natural segmentation.

The saved sklearn-flavor model accepts these four **standardized** columns in
exactly this order:

1. `total_area_z`
2. `rooms_z`
3. `antiguedad_z`
4. `floor_ratio_z`

For raw inputs, apply the logged population means and `std_ddof0` to the raw
features in the logged order. The model is **not a raw-input pipeline**; price,
geography and metro are not model inputs. The selected child contains
`preprocessing.json` and the descriptive group evidence. The sklearn flavor
and signature were verified by local reload of the actual selected model;
no model registry deployment has been performed.

The observed model URI is `models:/m-0eaeb974be1048f4b8b9e3b78ec38311`;
selected child `40d623bcaec646fc8b24f80cd7815f5a` belongs to parent
`9ae5b2b5278f4ea68e0dad785fb39601`. Reloaded predictions reproduced group
counts 17,013 / 17,778 / 13,696. Inertia is 105249.47420978473, silhouette
0.26193895321569005, Calinski-Harabasz 20429.903190566878 and Davies-Bouldin
1.346007550251782.

## Native runs and artifacts

The verified sequential execution created **55 native runs**; another complete
execution is expected to create 55 additional runs:
one stage-01 run, one stage-02 run, one stage-03 parent and 52 stage-03
configuration children. New executions intentionally create new run IDs; they
are not idempotent retrospective imports. Native runs carry
`native_execution=true` and `execution_mode=native` tags.

| Run | What to inspect |
| --- | --- |
| `01 \| Cleaning and EDA` | Input/output counts, cleaning losses, summaries, seven figures and path/size/hash dataset manifests. |
| `02 \| Objectives and preprocessing` | Cohort shape, feature order, population means/stds, scaling and role tables, one figure and dataset manifests. |
| `03 \| FINAL \| KMeans \| K=3 \| seed=99` | Summary only, not a second fit: selected algorithm/K/seed, criterion, source child ID, available selected metrics, profile table and model ID/URI. |
| Configuration children | Descriptive algorithm/parameter names and tags; the actual selected KMeans child is marked `FINAL` and owns its fitted model. Other trials are comparison evidence. |

The 52 children represent 22 KMeans, six DBSCAN statuses and 24 GMM
configurations. One existing DBSCAN memory guard is expected to block its fit;
`guard_blocked` is not a fitted model. K=1's undefined separation metrics
remain missing with a reason, not zero. Common silhouette, Calinski-Harabasz
and Davies-Bouldin metrics are attributed to the selected actual
representative seed, not every trial. Convergence is not accuracy.

Observed visible and tracked native figures were **7 / 1 / 49** across stages
01 / 02 / 03, or **57 total**. Current tables and figures are captured during
the run. Notebook-source artifacts contain code and Markdown without saved
outputs; they do not assert that older on-disk outputs came from the new run.
Dataset contents are not copied: manifests record paths, sizes and SHA-256.
Source snapshots bind current code and runtime artifacts, not older on-disk
output caches. The staging source override was limited to the test kernels;
normal root execution uses the project-root source binding.
Keep secrets out of notebook source because source code is archived as written.

A caught estimator fit error marks its configuration `FAILED`. A blocked
guard is recorded separately. A stage is not intentionally marked FINISHED
while known children are failed or running; interruption or errors outside a
caught fit can leave runs RUNNING and require investigation. Do not interpret
MLflow's run status alone as a scientific result.

## Preserved retrospective history

The existing historical registration is separate: **62 retrospective runs**
and **556 artifact files** were registered and independently checked before
native instrumentation. Their original IDs, retained per-run manifests and
artifact bytes must remain unchanged. They archive surviving notebook outputs,
reports and tables; they do not recreate deleted original run IDs, training
dates or unavailable fitted estimators. A historical registration status is
not proof that every historical configuration fitted successfully.

Do **not** reimport old history to run the new pipeline. The retrospective
importer's `--verify` reconstructs an identity from the **current** scientific
sources; the instrumented notebooks are a different snapshot, so that command
is not a verifier of the old source batch after instrumentation. Inspect the
retained original manifests/artifacts and their recorded hashes instead.

The native helper and runner suites passed 11 and six methods respectively;
the optional Windows symlink-creation subcheck was skipped. The completed run
also emitted nonfatal kernel TCP transport and shutdown warnings, and sklearn
feature-name prediction warnings. These checks are not a security guarantee.
The original notebooks, pre-publication backups, staged sources, executed
copies, evidence and test fixtures remain retained; no cleanup is required.
