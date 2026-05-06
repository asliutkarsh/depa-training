# DEPA Training — Overview

**DEPA Training** (Data Empowerment & Protection Architecture for Training) is a **techno-legal framework** that enables **privacy-preserving collaborative machine learning**. Multiple data owners can jointly train models on their combined datasets — without any party ever seeing another's raw data.

The reference implementation uses **Confidential Clean Rooms (CCRs)** — hardware-backed trusted execution environments on Azure — paired with a **digital contract ledger** to enforce data usage policies programmatically.

---

## High-Level Architecture

```mermaid
graph TB
    subgraph "Training Data Providers (TDPs)"
        TDP1["TDP A<br/>Datasets"]
        TDP2["TDP B<br/>Datasets"]
        TDP3["TDP C<br/>Datasets"]
    end

    subgraph "Contract Service"
        CS["Contract Ledger<br/>SCITT-based"]
        CT["Signed Contract<br/>(ε, δ, data terms)"]
    end

    subgraph "Confidential Clean Room (CCR)"
        PE["Policy Engine<br/>OPA Rego"]
        JOIN["Data Joiner<br/>Spark / Directory"]
        TRAIN["Training Runtime<br/>PyTorch / XGBoost"]
    end

    subgraph "Model Consumer"
        MC["Training Data Consumer<br/>(TDC)"]
        MODEL["Trained Model<br/>(Encrypted)"]
    end

    TDP1 -- "Encrypted datasets" --> CCR
    TDP2 -- "Encrypted datasets" --> CCR
    TDP3 -- "Encrypted datasets" --> CCR
    CS --> CT
    CT -- "Enforces contract terms" --> PE
    PE -- "Validates" --> JOIN
    PE -- "Validates" --> TRAIN
    JOIN --> TRAIN
    TRAIN --> MODEL
    MODEL --> MC
```

---

## Key Concepts

### Confidential Clean Room (CCR)
A hardware-enforced trusted execution environment deployed on **Azure Container Instances (ACI)**. Inside the CCR:
- Data is **decrypted only after attestation**
- The **policy engine** verifies the contract is satisfied
- The **training pipeline** runs in isolation
- No party — not even the cloud provider — can see inside

### Techno-Legal Framework
Two layers work together:

```mermaid
flowchart LR
    subgraph Legal
        L1["Signed Contract<br/>(Smart legal agreement)"]
        L2["Defines:<br/>- Data ownership<br/>- Privacy budget (ε, δ)<br/>- Allowed computations<br/>- Data retention<br/>- Liability"]
    end

    subgraph Technical
        T1["OPA Policy<br/>(policy.rego)"]
        T2["Enforces:<br/>- Read-only mounts<br/>- Dataset inclusion<br/>- Privacy constraints<br/>- Pipeline structure"]
    end

    L1 -- "Translated to" --> T1
    T1 -- "Verified at runtime" --> CCR
```

### Differential Privacy
Privacy budgets (ε = epsilon, δ = delta) are **contractually agreed** and **programmatically enforced**:
- The policy engine rejects pipelines that exceed the contracted budget
- Opacus `PrivacyEngine` clips gradients and adds calibrated noise
- A non-private baseline is trained alongside for comparison

---

## System Boundaries

```mermaid
flowchart TB
    subgraph "Outside CCR (Cleartext)"
        TDPs["Data Providers<br/>- Preprocess data<br/>- Encrypt with key<br/>- Upload to Blob"]
        TDC["Model Consumer<br/>- Provides base model<br/>- Downloads encrypted result<br/>- Decrypts locally"]
        CS2["Contract Ledger<br/>- Sign contracts<br/>- Record transactions"]
    end

    subgraph "Inside CCR (Encrypted → Decrypted)"
        direction TB
        AT["Attestation<br/>& Key Release"]
        PE2["Policy Check<br/>OPA eval"]
        EXEC["Pipeline Execution<br/>Join + Train + Eval"]
    end

    TDPs -- "Encrypted data + model" --> AT
    AT --> PE2
    PE2 --> EXEC
    EXEC -- "Encrypted output" --> TDC
    CS2 -. "Contract fetched" .-> PE2
```

---

## Repository Structure

```
depa-training/
├── src/                      # Core runtime
│   ├── train/               # pytrain package (pipeline executor)
│   ├── encfs/               # Encrypted filesystem sidecar script
│   └── policy/              # OPA Rego policy
├── scenarios/                # Training scenarios (5 built-in)
│   ├── covid/               # 3-party COVID classification
│   ├── brats/               # 4-party brain tumor segmentation
│   ├── credit-risk/         # 4-party XGBoost credit risk
│   ├── cifar10/             # Single-party image classification
│   └── mnist/               # Single-party digit recognition
├── gui-demo/                # Flask web UI
├── ci/                      # Container build scripts
├── build-your-own-scenario/ # Scenario scaffold generator
├── external/                # Git submodules
│   ├── confidential-sidecar-containers/
│   └── contract-ledger/
└── docs/                    # Documentation (you are here)
```

---

## Quick Start

```bash
# 1. Clone with submodules
git clone --recursive https://github.com/iSPIRT/depa-training
cd depa-training

# 2. Install prerequisites
./install-prerequisites.sh

# 3. Launch GUI demo
./launch-demo.sh
```

**Next:** [Architecture Deep Dive →](architecture.md) | [Prerequisites →](prereq.md)
