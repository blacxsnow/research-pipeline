# PIPE-001: RESEARCH PLATFORM INFRASTRUCTURE REPORT

**Date:** 2026-06-04
**Status:** Complete

---

## Summary

PIPE-001 transformed an ECG-specific codebase into a reusable biomedical AI research platform. The existing ECG foundation-model project was isolated into `implementations/ecg_foundation/`, and a modality-agnostic platform was built at the root with 15 top-level subsystems covering the full research lifecycle.

---

## Directory Tree

```
research_pipeline/
│
├── README.md                          # Root platform documentation
├── implementations/                   # Modality-specific research projects
│   ├── README.md
│   └── ecg_foundation/                # ECG foundation-model project (moved intact)
│       ├── AGENTS.md
│       ├── audits/
│       ├── benchmarks/
│       ├── checkpoints/               # 152 checkpoint files
│       ├── datasets/
│       ├── docs/                      # 60+ audit reports
│       ├── foundation_corpus/
│       ├── metadata/
│       ├── outputs/
│       ├── project_memory/            # 9 operational memory files
│       ├── pyproject.toml
│       ├── reports/
│       ├── results/                   # 141 audit result files
│       ├── scripts/                   # 52 audit/training scripts
│       ├── src/                       # 27 source files
│       ├── tests/                     # 13 test files, 259 tests
│       ├── tmp/
│       └── Telegram_Notify_Bot_README.md
│
├── memory/                            # RESEARCH MEMORY SYSTEM
│   ├── README.md
│   ├── PROJECT_STATE.md               # Current objective, milestones, blockers
│   ├── CRITICAL_RULES.md              # Non-negotiable operating rules
│   ├── ENVIRONMENT.md                 # Python, CUDA, conda configuration
│   ├── DECISIONS.md                   # Key decisions with rationale
│   ├── OPEN_QUESTIONS.md              # Unresolved questions
│   ├── ASSUMPTIONS.md                 # Tracked assumptions (Unverified/Validated/Rejected)
│   ├── KNOWN_FAILURES.md              # Failure registry with impact and prevention
│   ├── RISKS.md                       # Technical, operational, dataset, bias risks
│   ├── CHANGELOG.md                   # Append-only action log
│   └── PROJECT_TIMELINE.md            # Milestone timeline
│
├── governance/                        # GOVERNANCE SYSTEM
│   ├── README.md
│   ├── BIAS_REGISTER.md               # 15+ bias entries across datasets and models
│   ├── LEAKAGE_REGISTER.md            # 5 leakage sources tracked with mitigations
│   ├── DATASET_LIMITATIONS.md         # 9 datasets with documented limitations
│   ├── VALIDATION_RULES.md            # Internal/external/ablation validation standards
│   ├── REPRODUCIBILITY_RULES.md       # Environment, data, training, evaluation standards
│   ├── ACCEPTANCE_CRITERIA.md         # 4 acceptance levels (Exploratory→Production)
│   ├── MODEL_GOVERNANCE.md            # 5-stage model lifecycle
│   └── ETHICS_AND_SAFETY.md           # Data ethics, safety, deployment ethics
│
├── literature/                        # LITERATURE SYSTEM
│   ├── README.md                      # Paper summary template + quick reference index
│   ├── foundation_models/README.md    # BERT, MAE, wav2vec2, DINO, SimCLR, BYOL
│   ├── biomedical_foundation_models/README.md  # HeartBEiT, ECG-FM, BioBERT
│   ├── evaluation/README.md
│   ├── governance/README.md
│   ├── deployment/README.md
│   └── summaries/README.md
│
├── audits/                            # AUDIT FRAMEWORK
│   ├── README.md
│   ├── intake/                        # Dataset intake audits
│   ├── dataset/                       # Dataset quality audits
│   ├── architecture/                  # Model architecture audits
│   ├── training/                      # Training pipeline audits
│   ├── evaluation/                    # Evaluation methodology audits
│   ├── deployment/                    # Deployment readiness audits
│   └── postmortems/                   # Failure analysis
│
├── datasets/                          # DATASET GOVERNANCE
│   ├── README.md
│   ├── registry/
│   │   └── dataset_registry.yaml      # Schema with 17 fields per dataset
│   ├── intake_audits/                 # Per-dataset intake reports
│   ├── metadata/                      # Extended metadata and manifests
│   └── policies/                      # Usage policies
│
├── models/                            # MODEL GOVERNANCE
│   ├── README.md
│   ├── registry/
│   │   └── model_registry.yaml        # Model registry schema
│   ├── model_cards/                   # Per-model documentation
│   ├── checkpoints/                   # Model weights
│   └── evaluations/                   # Evaluation results
│
├── experiments/                       # EXPERIMENT MANAGEMENT
│   ├── README.md
│   ├── active/                        # Running experiments
│   ├── archived/                      # Completed experiments
│   ├── failed/                        # Terminated experiments
│   └── templates/
│       └── experiment_registry.yaml   # Experiment tracking schema
│
├── benchmarks/                        # BENCHMARK FRAMEWORK
│   ├── README.md
│   ├── registry/
│   │   └── benchmark_registry.yaml    # Benchmark registry schema
│   ├── definitions/                   # Detailed benchmark defs
│   ├── leaderboards/                  # Result leaderboards
│   └── evaluation_protocols/          # Standardized procedures
│
├── deployment/                        # DEPLOYMENT FRAMEWORK
│   ├── README.md
│   ├── local/                         # Local/laptop configs
│   ├── remote/                        # Headless server configs
│   ├── cloud/                         # Cloud deployment configs
│   ├── migration/                     # Environment migration
│   ├── runpod/                        # RunPod configs
│   ├── monitoring/                    # Deployment health
│   └── cost_tracking/                 # Compute costs
│
├── monitoring/                        # MONITORING SYSTEM
│   ├── README.md
│   ├── training/                      # Training metrics
│   ├── infrastructure/                # GPU/CPU/storage
│   ├── costs/                         # Cost tracking
│   └── alerts/                        # Alert configs
│
├── reports/                           # REPORTS
│   ├── README.md
│   ├── milestone_reports/
│   ├── audit_reports/
│   ├── deployment_reports/
│   └── postmortems/
│
├── templates/                         # DOCUMENT TEMPLATES
│   ├── README.md
│   ├── DATASET_INTAKE.md              # Full intake audit template
│   ├── AUDIT_TEMPLATE.md              # General audit template
│   ├── MODEL_CARD.md                  # Model documentation card
│   ├── EXPERIMENT_TEMPLATE.md         # Experiment plan template
│   ├── PROJECT_START_CHECKLIST.md     # 25-item start checklist
│   ├── PROJECT_CLOSEOUT_CHECKLIST.md  # 23-item closeout checklist
│   └── DEPLOYMENT_READINESS.md        # 20-item readiness review
│
├── resources/                         # KNOWLEDGE REPOSITORY
│   ├── README.md
│   ├── foundation_models/README.md    # BERT, MAE, wav2vec2, DINO, SimCLR, BYOL
│   ├── datasets/README.md             # Dataset reference (all modalities)
│   ├── benchmarks/README.md           # Benchmark reference
│   ├── standards/README.md            # File formats, ontologies, conventions
│   └── references/README.md           # General reference
│
├── docs/                              # PLATFORM DOCUMENTATION
│   └── README.md
│
└── tooling/                           # FUTURE AUTOMATION
    ├── README.md
    ├── scripts/
    ├── validators/
    ├── generators/
    └── automation/
```

---

## Subsystem Purposes

### 1. Memory System (`memory/`)
The operating memory for LLM agents and researchers. Prevents context loss across sessions by maintaining persistent project state. Every task starts by reading the memory files, and every significant action is logged.

**Key innovation:** Assumptions are tracked individually with validation status (Unverified → Validated/Rejected) and evidence links. This prevents stale assumptions from silently influencing decisions.

### 2. Governance System (`governance/`)
Central register for all quality-control artifacts. The bias register explicitly tracks 15+ bias sources across datasets and models. The leakage register catalogues 5 leakage sources with risk levels and mitigations. Four acceptance levels (Exploratory → Validated → Robust → Production) provide graduated rigor.

### 3. Literature System (`literature/`)
Standardized paper summaries ensure knowledge is captured consistently. The quick-reference index maps general FMs (BERT, MAE, wav2vec2) and biomedical FMs (HeartBEiT, ECG-FM) to specific project relevance.

### 4. Audit Framework (`audits/`)
Covers the full audit lifecycle: intake → dataset → architecture → training → evaluation → deployment → postmortem. This mirrors the proven audit methodology from the ECG project (40+ audits completed) and makes it reusable.

### 5. Dataset Governance (`datasets/`)
Registry schema with 17 fields per dataset plus ingestion pipeline (intake audit → metadata → policies). The existing 11-dataset registry from the ECG project demonstrates the pattern.

### 6. Model Governance (`models/`)
Registry + model cards + checkpoints + evaluations. The 5-stage lifecycle (Development → Validation → External Validation → Production → Deprecated) matches the acceptance criteria levels.

### 7. Experiment Management (`experiments/`)
Lifecycle tracking with active/archived/failed states. Each experiment records objective, configuration, success criteria, evidence, and decision. The experiment registry schema provides structured tracking.

### 8. Benchmark Framework (`benchmarks/`)
Registry + definitions + leaderboards + evaluation protocols. Supports comparison across experiments and implementations.

### 9. Deployment Framework (`deployment/`)
Covers laptop → headless server → RunPod → AWS → hybrid. Includes migration procedures and cost tracking for each environment.

### 10. Monitoring System (`monitoring/`)
Tracks training metrics, GPU/CPU/storage utilization, costs, and alerts. Critical for long-running experiments (e.g., FM-010 Stage 3 at ~45h).

### 11. Reports (`reports/`)
Standardized report structure for milestones, audits, deployments, and postmortems.

### 12. Templates (`templates/`)
7 reusable templates enforcing consistent documentation. The project start checklist covers 25 items across 5 categories (governance, data, memory, infrastructure, literature, experiments). The closeout checklist covers 23 items across 4 categories.

### 13. Resources Library (`resources/`)
Knowledge-only repository covering foundation models, datasets, benchmarks, standards, and references. No implementation code — serves as a quick-reference knowledge base.

### 14. Documentation (`docs/`)
Platform-level documentation. Implementation-specific docs live alongside their implementations.

### 15. Tooling (`tooling/`)
Future home for automation: memory validation, experiment registration, audit generation, model-card generation, dataset registry validation.

---

## Implemented Templates

| Template | Sections | Use Case |
|----------|----------|----------|
| DATASET_INTAKE.md | 7 sections (Identity, Statistics, Quality, Leakage, Integration, Decision, Artifacts) | First-use dataset validation |
| AUDIT_TEMPLATE.md | 8 sections (Objective through Next Actions) | Standardized audit reports |
| MODEL_CARD.md | 10 sections (Details through Deployment Status) | Model documentation |
| EXPERIMENT_TEMPLATE.md | 8 sections (Objective through Lessons Learned) | Experiment planning |
| PROJECT_START_CHECKLIST.md | 25 items in 6 categories | Project initiation |
| PROJECT_CLOSEOUT_CHECKLIST.md | 23 items in 4 categories | Project completion |
| DEPLOYMENT_READINESS.md | 20 items in 6 categories | Production gate review |

---

## Future Automation Opportunities

### 1. Memory Validation (`tooling/validators/`)
- Check that all required memory files exist and are up-to-date.
- Verify CHANGELOG entries are present for significant changes.
- Validate that PROJECT_STATE.md current date matches expectations.

### 2. Experiment Registration (`tooling/scripts/`)
- Automate experiment ID generation.
- Create experiment directory structure from template.
- Register experiment in `experiments/templates/experiment_registry.yaml`.

### 3. Audit Report Generation (`tooling/generators/`)
- Generate audit report from structured data (JSON results + config).
- Link audit to experiment ID and checkpoint hash.
- Auto-populate results tables.

### 4. Model Card Generation (`tooling/generators/`)
- Extract training config, dataset info, and evaluation results.
- Generate model card markdown from experiment record.
- Link checkpoint hash and evaluation results.

### 5. Dataset Registry Validation (`tooling/validators/`)
- Verify all registry fields are populated.
- Check for missing intake audits.
- Validate dataset split hashes.

### 6. CI/CD Pipeline (`tooling/automation/`)
- Run tests on commit.
- Validate memory file consistency.
- Check governance file updates.
- Verify experiment registrations are complete.

---

## Recommended Next Milestones

### PIPE-002: Automation Layer
Build the tooling/ validators and generators to automate routine tasks:
1. Memory validation script
2. Experiment registration script
3. Audit report generator (MVP)
4. Registry validation script

### PIPE-003: Cross-Modal Validation
Test the platform with a non-ECG modality (e.g., EEG or clinical NLP):
1. Create `implementations/eeg_example/` from template
2. Run through project start checklist
3. Conduct first dataset intake audit under platform
4. Identify platform gaps or overfits to ECG modality

### PIPE-004: Continuous Integration
Establish automated validation:
1. GitHub Actions (or equivalent) for memory validation
2. Pre-commit hooks for governance file updates
3. Automated test running
4. Report generation on milestone completion

### PIPE-005: ECG Deep Integration
Migrate the ECG foundation-model project's 40+ audits into the platform audit framework:
1. Create cross-reference from new audit directories to existing reports
2. Populate model cards for all 152 checkpoints
3. Populate dataset registry for all 11 datasets
4. Populate benchmark registry for all benchmarks
5. Register all completed experiments

---

## Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Platform creates overhead for small projects | Medium | Medium | Templates are optional; use what fits |
| Memory files become stale | High | Medium | Automated validation (PIPE-002) |
| Governance files too detailed to maintain | Medium | Low | Focus on current project only; retrospective fills |
| ECG-specific assumptions leak into platform | Low | High | Implementation isolation pattern |
| Automation not built (tooling stays empty) | Medium | Medium | Manual workflows are still valid |

---

## Appendix A: ECG Foundation Model Migration

The existing ECG project at `implementations/ecg_foundation/` contains:

- **152** checkpoint files (delineation, multi-task, FM stages, R-peak detectors)
- **52** audit and training scripts
- **27** source Python files in `src/`
- **13** test files with **259** passing tests
- **141** result JSON files and visualizations
- **40+** completed audits (ISP integration through FM-010A)
- **9** project_memory/ files with full operational history
- **9** dataset loaders
- **60+** documentation files in `docs/`
- **1** foundation corpus with 866,986 ECGs across 225,373 subjects

The migration was a pure move — no files were modified. The ECG project remains fully functional at its new location.

---

## Appendix B: File Count Summary

| Subsystem | Files Created |
|-----------|--------------|
| Root README | 1 |
| implementations/ | 2 (README + moved) |
| memory/ | 11 (README + 10 content files) |
| governance/ | 9 (README + 8 content files) |
| literature/ | 7 (7 READMEs) |
| audits/ | 1 (README) |
| datasets/ | 2 (README + registry schema) |
| models/ | 2 (README + registry schema) |
| experiments/ | 2 (README + registry schema) |
| benchmarks/ | 2 (README + registry schema) |
| deployment/ | 1 (README) |
| monitoring/ | 1 (README) |
| reports/ | 1 (README) |
| templates/ | 8 (README + 7 templates) |
| resources/ | 6 (README + 5 category READMEs) |
| docs/ | 1 (README) |
| tooling/ | 1 (README) |
| **Total** | **58 new files** |

Plus ~1,500 existing files moved into implementations/ecg_foundation/.

---

## Addendum: PIPE-001A — Research Knowledge Layer (Post-Assessment Additions)

Following assessment review, the following subsystems were added (2026-06-04):

### New Subsystems

#### research/ (Hypotheses + Evidence + Artifacts)

| Directory | Purpose |
|-----------|---------|
| `research/hypotheses/` | Scientific hypotheses, each tracked from proposal through validation/rejection |
| `research/hypotheses/hypothesis_registry.yaml` | Structured hypothesis registry schema |
| `research/evidence/claims/` | Claims with supporting and conflicting evidence links |
| `research/evidence/supporting/` | Evidence supporting specific claims |
| `research/evidence/conflicting/` | Evidence contradicting specific claims |
| `research/artifacts/` | Provenance and lineage tracking |
| `research/artifacts/lineage/` | Artifact lineage chains (checkpoint → experiment → config → dataset → code) |

**Why these matter:** The hypothesis → experiment → evidence → artifact chain is the foundation of scientific reasoning. Without explicit hypotheses, experiments lack motivation. Without evidence graphs, literature becomes unlinked knowledge. Without lineage, checkpoints become orphaned.

#### datasets/versions/

| Directory | Purpose |
|-----------|---------|
| `datasets/versions/registry.yaml` | Dataset version schema with integrity hashes and split hashes |
| `datasets/versions/` | Per-version metadata for every dataset |

**Why this matters:** Biomedical research becomes irreproducible once datasets change. Versioning with tree hashes and split hashes ensures every experiment references a frozen, verifiable data snapshot.

#### monitoring/scientific/

| Directory | Purpose |
|-----------|---------|
| `monitoring/scientific/` | Scientific drift: embedding shift, class imbalance drift, representation collapse, OOD detection |

**Why this matters:** GPU utilization monitoring is table stakes. Scientific drift monitoring — detecting when your model's representations silently degrade or your evaluation distribution shifts — is what keeps research valid over time.

#### clinical/

| Directory | Purpose |
|-----------|---------|
| `clinical/ontologies/` | SNOMED-CT, ICD, LOINC, RxNorm |
| `clinical/regulatory/` | FDA, MDR, clinical decision support guidance |
| `clinical/phenotypes/` | Clinical phenotype definitions |

**Why this matters:** If the long-term goal is computational medicine / digital health, these components are inevitable. Adding them now (as empty scaffolding) prevents the platform from silently becoming ECG-only.

#### multimodal/

| Directory | Purpose |
|-----------|---------|
| `multimodal/ecg/` | ECG modality — first implementation live |
| `multimodal/eeg/` | EEG — future |
| `multimodal/ehr/` | EHR — future |
| `multimodal/imaging/` | Medical imaging — future |
| `multimodal/clinical_nlp/` | Clinical NLP — future |
| `multimodal/wearables/` | Wearable signals — future |

**Why this matters:** Structural forcing function. Each new modality gets documented modality-specific considerations (sampling rates, ontologies, leakage risks) before implementation begins.

### Consolidations

- **Removed** `reports/postmortems/` (redundant with `audits/postmortems/` which is the canonical location)
- Clarified boundary: `literature/` = papers and summaries; `resources/` = standards, links, references

### Updated File Count

| Subsystem | Files Created |
|-----------|--------------|
| research/ | 6 (README + registry + 4 sub-READMEs) |
| datasets/versions/ | 2 (README + registry.yaml) |
| monitoring/scientific/ | 1 (README) |
| clinical/ | 1 (README) |
| multimodal/ | 7 (README + 6 modality READMEs) |
| reports/ | -1 (removed postmortems/) |
| **PIPE-001A total** | **16 new files** |
| **Platform cumulative** | **74 new files** |

---

## Assessment Scores (Reviewer)

| Area | Score | Notes |
|------|-------|-------|
| Research Governance | 9/10 | Bias register, leakage register, acceptance criteria before experiments |
| Reproducibility | 8.5/10 | Environment, data, training, evaluation rules defined; versioning added |
| LLM-Agent Compatibility | 9.5/10 | Memory system is highest-ROI component for agent-assisted research |
| Multi-Project Scalability | 8.5/10 | Platform/implementation separation is the correct abstraction |
| Biomedical Research Readiness | 9/10 | Audit-first mindset; clinical/multimodal scaffolding in place |
| Automation Readiness | 8/10 | Tooling scaffolded; validators/generators identified but not built |
| Solo Researcher Practicality | 7.5/10 | Some components (deployment/cloud, clinical/regulatory) are premature for current hardware |

### Strengths

1. **Platform/implementation separation** — correct abstraction used by serious ML organizations.
2. **Memory subsystem** — explicitly tracks assumptions, decisions, failures; combats research amnesia.
3. **Governance before training** — bias register, leakage register, dataset limitations documented before experiments (not after).
4. **Audit-first mindset** — stage-gate process (intake → dataset → architecture → training → evaluation → deployment → postmortem).
5. **Experiment lifecycle** — active/archived/failed separation preserves negative results.

### What Changed After Assessment

| Finding | Action |
|---------|--------|
| Missing hypotheses subsystem | Added `research/hypotheses/` with HYP template + registry |
| Missing evidence graph | Added `research/evidence/` with claims, supporting, conflicting |
| Missing artifact provenance | Added `research/artifacts/` with lineage tracking |
| Missing data versioning | Added `datasets/versions/` with integrity hashes |
| Monitoring missing scientific drift | Added `monitoring/scientific/` |
| Risk of platform becoming ECG-only | Added `clinical/` and `multimodal/` scaffolding |
| reports/postmortems vs audits/postmortems duplicate | Consolidated to `audits/postmortems/` |
| literature/ vs resources/ boundary fuzzy | Clarified: papers vs standards/references |

---

## Recommended Roadmap (Revised)

### PIPE-001A ✅ Research Knowledge Layer (Complete)
Hypotheses, evidence graph, artifact lineage

### PIPE-002 Next → Automation Layer
Memory validation, experiment registration, audit generator

### PIPE-003 Cross-Modal Validation
Test platform with non-ECG modality (EEG or clinical NLP)

### PIPE-004 CI/CD Integration
Automated validation on commit, pre-commit hooks

### PIPE-005 ECG Deep Integration
Migrate 40+ ECG audits into platform structure, populate all registries
