# Architecture Deep Dive

This document details the internal architecture of DEPA Training — the runtime, policy engine, encrypted filesystem, container design, and how they interact.

---

## 1. Component Architecture

```mermaid
graph TB
    subgraph "Docker: depa-training-encfs"
        ES["encfs.sh"]
        SCITT["SCITT Client<br/>(pyscitt)"]
        OPA["OPA v0.53.0"]
        RF["remotefs<br/>Azure Files fuse mount"]
        AKV["Azure Key Vault<br/>integration"]
    end

    subgraph "Docker: depa-training"
        PT["pytrain CLI<br/>(Python package)"]
        TORCH["PyTorch / Opacus"]
        SPARK["PySpark"]
        XGB["XGBoost / dp-XGBoost"]
        SKL["scikit-learn"]
    end

    subgraph "Azure Cloud"
        ACI["Azure Container Instance"]
        BLOB["Azure Blob Storage"]
        KV["Azure Key Vault (HSM)"]
    end

    subgraph "External"
        CL["Contract Ledger"]
    end

    ES --> SCITT
    ES --> OPA
    ES --> RF
    ES --> AKV
    RF --> BLOB
    AKV --> KV
    SCITT --> CL
    OPA --> ES

    ES -- "Writes pipeline_config.json to<br/>shared /mnt/remote/config" --> PT
    PT --> TORCH
    PT --> SPARK
    PT --> XGB
    PT --> SKL
```

---

## 2. Container Design

### Container: `depa-training` (Training Runtime)

```mermaid
flowchart LR
    subgraph "Dockerfile.train"
        BASE["Ubuntu 22.04"]
        PY["Python 3"]
        JAVA["OpenJDK 17<br/>(for Spark)"]
        TORCH_I["PyTorch + torchvision<br/>(CPU)"]
        PYS["PySpark"]
        OP["Opacus 1.5.3"]
        ON["ONNX + onnx2pytorch"]
        XG["XGBoost + dp-XGBoost"]
        CV["OpenCV + Pillow<br/>MonAI 1.4.0"]
        SAFE["safetensors + h5py"]
        PT_I["pytrain wheel<br/>(from src/train/)"]
        RUN["run.sh<br/>(waits for config)"]
    end

    BASE --> PY
    BASE --> JAVA
    PY --> TORCH_I
    PY --> PYS
    PY --> OP
    PY --> ON
    PY --> XG
    PY --> CV
    PY --> SAFE
    PY --> PT_I
    PY --> RUN
```

### Container: `depa-training-encfs` (Encrypted Filesystem Sidecar)

```mermaid
flowchart LR
    subgraph "Dockerfile.encfs"
        BASE2["Alpine 3.17"]
        CRYPTO["cryptsetup + fuse"]
        BINS["azmount, remotefs,<br/>get-snp-report"]
        SCITT2["pyscitt wheel"]
        OPA2["OPA binary"]
        POL["policy.rego"]
        ES2["encfs.sh"]
    end

    BASE2 --> CRYPTO
    BASE2 --> BINS
    BASE2 --> SCITT2
    BASE2 --> OPA2
    BASE2 --> POL
    BASE2 --> ES2
```

---

## 3. ENCFS Startup Sequence

The encrypted filesystem sidecar (`encfs.sh`) orchestrates the secure boot of the CCR:

```mermaid
sequenceDiagram
    participant ACI as Azure Container Instance
    participant ENCFS as encfs.sh Sidecar
    participant CL as Contract Ledger
    participant AKV2 as Azure Key Vault
    participant OPA2 as OPA Engine
    participant FS as remotefs (FUSE)
    participant TRAIN as depa-training

    ACI->>ENCFS: Start container
    ENCFS->>ENCFS: Validate env vars (Contract, ContractService, PipelineConfig)
    
    ENCFS->>CL: scitt retrieve-contracts
    CL-->>ENCFS: Contract payload (datasets, keys, constraints)

    ENCFS->>ENCFS: Build config.json (encfs params + pipeline config)

    ENCFS->>OPA2: opa eval data.policy.allowed
    OPA2->>OPA2: Check: all_datasets_in_contract_included
    OPA2->>OPA2: Check: modeller_filesystem_mounted
    OPA2->>OPA2: Check: valid_pipeline (privacy budget, last stage)
    OPA2-->>ENCFS: true/false

    alt Policy Passes
        ENCFS->>FS: remotefs (mount encrypted volumes)
        FS-->>AKV2: Attest → key released
        AKV2-->>FS: Decryption keys
        FS-->>ENCFS: Volumes mounted at /mnt/remote/{provider}
        ENCFS->>TRAIN: Write pipeline_config.json → /mnt/remote/config/
        ENCFS->>ENCFS: Sleep forever (keep-alive)
    else Policy Fails
        ENCFS->>ENCFS: Exit with error
    end
```

---

## 4. Policy Engine (OPA Rego)

The policy file `src/policy/policy.rego` enforces three gate conditions:

```mermaid
flowchart TD
    START["data.policy.allowed"] --> ALL["all_datasets_in_contract_included?"]
    ALL -->|Yes| MOD["modeller_filesystem_mounted?"]
    MOD -->|Yes| PIP["valid_pipeline?"]
    PIP -->|Yes| ALLOW["✅ allowed = true"]
    
    ALL -->|"No (dataset missing<br/>or wrong mount)"| DENY["❌ denied"]
    MOD -->|"No (wrong<br/>filesystem count)"| DENY
    PIP -->|"No"| DENY

    subgraph valid_pipeline
        DP["data_has_privacy_constraints?"]
        DP -->|Yes| PRIV["last_stage_is_private_training?"]
        PRIV -->|Yes| BUDGET["min_privacy_budget_allocated?"]
        BUDGET -->|Yes| PASS["✅"]
        
        DP -->|No| STAGE["last_stage_is_training?"]
        STAGE -->|Yes| PASS
    end
```

**What the policy verifies:**

| Rule | Condition | Purpose |
|---|---|---|
| `all_datasets_in_contract_included` | Every dataset in the contract has a matching read-only Azure filesystem mounted at `/mnt/remote/{owner}` with matching key vault endpoint and key ID | Prevents data omission or substitution |
| `modeller_filesystem_mounted` | Exactly right number of filesystems (providers + optionally 2 for model/config) | Prevents extra unauthorized data |
| `last_stage_is_private_training` | Last pipeline stage has `is_private: true` when privacy constraints exist | Privacy is not optional when contracted |
| `min_privacy_budget_allocated` | Pipeline epsilon ≤ minimum epsilon across all dataset constraints | Privacy budget compliance |

---

## 5. Pipeline Executor (`pytrain`)

```mermaid
classDiagram
    class TaskBase {
        +execute(config)*
    }

    class SparkJoin {
        +execute(config)
        -create_spark_session()
        -validate_and_get_query()
        -build_dataset_info()
        -prepare_joined_dataset()
        -remove_identifiers()
    }

    class DirectoryJoin {
        +execute(config)
        -join_datasets()
    }

    class Train_DL {
        +execute(config)
        -init()
        -load_data()
        -load_model()
        -load_optimizer()
        -load_loss_fn()
        -make_dprivate()
        -train()
        -save_model()
        -inference_eval()
    }

    class Train_XGB {
        +execute(config)
    }

    class PipelineExecutor {
        -steps[]
        +load_pipeline_from_json(json_file)
        +execute_pipeline()
    }

    TaskBase <|-- SparkJoin
    TaskBase <|-- DirectoryJoin
    TaskBase <|-- Train_DL
    TaskBase <|-- Train_XGB
    PipelineExecutor *--> "1..*" TaskBase
```

The `PipelineExecutor` reads a JSON config and dynamically instantiates each step class by name:

```json
{
  "pipeline": [
    { "name": "SparkJoin",  "config": { ... } },
    { "name": "Train_DL",   "config": { ... } }
  ]
}
```

---

## 6. Data Flow During Training

```mermaid
flowchart TD
    subgraph "Step 1: Data Joining"
        ICMR["ICMR: /mnt/remote/icmr/<br/>dp_icmr_standardised_anon.csv"]
        COWIN["Cowin: /mnt/remote/cowin/<br/>dp_cowin_standardised_anon.csv"]
        INDEX["Index: /mnt/remote/index/<br/>dp_index_standardised_anon.csv"]
        JOIN["SparkJoin<br/>SELECT ... JOIN ..."]
        JOINED["Joined dataset<br/>→ /tmp/covid_joined.csv"]
    end

    subgraph "Step 2: Model Preparation"
        BM["Base model ONNX<br/>→ /mnt/remote/model/model.onnx"]
        CONV["ConvertModel<br/>(ONNX → PyTorch)"]
    end

    subgraph "Step 3: Training"
        LOAD["DataLoader<br/>(train/val/test splits)"]
        OPT["Optimizer (SGD)"]
        LOSS["Loss (BCELoss)"]
        DP["PrivacyEngine<br/>make_private_with_epsilon()"]
        TRAIN_STEP["Train Loop<br/>(forward + backward)"]
        BASELINE["Non-private baseline<br/>for comparison"]
    end

    subgraph "Step 4: Output"
        SAVE["Save trained model<br/>→ /mnt/remote/output/<br/>trained_model.onnx"]
        EVAL["Evaluation metrics<br/>(accuracy, F1, AUC)"]
    end

    ICMR --> JOIN
    COWIN --> JOIN
    INDEX --> JOIN
    JOIN --> JOINED
    BM --> CONV
    JOINED --> LOAD
    CONV --> TRAIN_STEP
    LOAD --> TRAIN_STEP
    OPT --> TRAIN_STEP
    LOSS --> TRAIN_STEP
    DP --> TRAIN_STEP
    TRAIN_STEP --> BASELINE
    TRAIN_STEP --> SAVE
    TRAIN_STEP --> EVAL
```

---

## 7. Security Model

```mermaid
flowchart TD
    subgraph "Data at Rest"
        AT_REST["Encrypted in Azure Blob Storage<br/>AES-256"]
    end

    subgraph "Key Management"
        KMS["Azure Key Vault (HSM-backed)"]
        KRP["Key Release Policy<br/>(bound to attested<br/>CCR policy)"]
    end

    subgraph "Data in Use"
        ATTEST["Hardware Attestation<br/>(AMD SEV-SNP)"]
        DECRYPT["Decrypted in-memory<br/>inside enclave"]
    end

    subgraph "Post-Processing"
        ENCRYPT_OUT["Output re-encrypted<br/>before leaving CCR"]
    end

    AT_REST --> KMS
    KMS --> KRP
    KRP --> ATTEST
    ATTEST --> DECRYPT
    DECRYPT --> ENCRYPT_OUT
```

**Security properties:**
- **No pickle formats** allowed (`.pkl`, `.pt`, `.npy`, `.joblib` — blocked for security)
- Data is **never in cleartext on disk outside the CCR**
- Contract terms are **immutable** on the SCITT ledger
- Policy is **evaluated before any data is decrypted**

**Next:** [Pipeline Flow →](pipeline-flow.md) | [Deployment Guide →](deployment-guide.md)
