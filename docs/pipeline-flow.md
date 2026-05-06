# Pipeline Execution Flow

The training pipeline is a **configurable sequence of steps** defined in JSON. Each step is a class that inherits from `TaskBase` and implements an `execute(config)` method.

---

## Pipeline Configuration Structure

```json
{
  "pipeline": [
    { "name": "SparkJoin",  "config": { ... } },
    { "name": "Train_DL",   "config": { ... } }
  ]
}
```

The `PipelineExecutor` loads this JSON and **dynamically instantiates** each step by matching `name` to a Python class in its namespace.

---

## Available Step Types

```mermaid
graph TD
    subgraph "Join Steps"
        SJ["SparkJoin<br/>SQL-based horizontal join<br/>(CSV, Parquet, HDF5)"]
        DJ["DirectoryJoin<br/>Directory merge for images<br/>(NIfTI, PNG)"]
    end

    subgraph "Training Steps"
        TD["Train_DL<br/>PyTorch deep learning<br/>+ Opacus DP"]
        TX["Train_XGB<br/>XGBoost (classical ML)<br/>+ dp-XGBoost"]
    end

    SJ --> TD
    SJ --> TX
    DJ --> TD
    DJ --> TX
```

---

## Complete Training Flow

```mermaid
sequenceDiagram
    participant C as Config (pipeline_config.json)
    participant PE as PipelineExecutor
    participant J as Join Step
    participant DS as Dataset Loader
    participant M as Model Loader
    participant OPTIM as Optimizer
    participant L as Loss Function
    participant PE2 as Privacy Engine
    participant T as Training Loop
    participant S as Model Saver
    participant E as Evaluator

    PE->>C: load_pipeline_from_json()
    PE->>PE: iterate steps

    Note over PE,J: ----- JOIN STEP -----
    PE->>J: execute(config)
    J->>J: Load TDP datasets
    J->>J: Validate SQL query
    J->>J: Register temp views
    J->>J: Execute joining SQL
    J->>J: Drop duplicates, identifiers
    J->>J: Save joined dataset → /tmp/

    Note over PE,DS: ----- TRAINING STEP -----
    PE->>TD: Train_DL.execute(config)
    TD->>TD: init(config)

    TD->>DS: load_data()
    DS->>DS: create_dataset() from config
    DS->>DS: Create train/val/test DataLoaders

    TD->>M: load_model()
    M->>M: ONNX → ConvertModel (PyTorch)
    M->>M: OR Safetensors → ModelFactory
    M->>M: Copy for non-private baseline (if DP)

    TD->>OPTIM: load_optimizer()
    OPTIM->>OPTIM: SGD / Adam / etc.

    TD->>L: load_loss_fn()
    L->>L: BCELoss / CrossEntropyLoss / custom

    alt is_private == true
        TD->>PE2: make_dprivate()
        PE2->>PE2: Clamp delta ≤ 1/N
        PE2->>PE2: PrivacyEngine.make_private_with_epsilon()
        PE2->>PE2: ε=1.0, δ=0.01, max_grad_norm=0.1
    end

    TD->>T: train()
    loop for each epoch
        T->>T: Forward pass
        T->>T: Compute loss
        T->>T: Backward pass (clipped if DP)
        T->>T: optimizer.step()
        T->>T: Log epsilon (if DP)
    end

    opt is_private == true
        T->>T: Train non-private baseline
    end

    TD->>S: save_model()
    S->>S: Export as ONNX / Safetensors
    S->>S: Write to /mnt/remote/output/

    TD->>E: inference_eval()
    E->>E: Compute accuracy, F1, AUC, etc.
    E->>E: Log results
```

---

## SparkJoin: Data Joining Details

```mermaid
flowchart TD
    INPUT["pipeline_config.json<br/>{ datasets, joined_dataset }"]
    
    INPUT --> PARSE["load_tdp_list()<br/>load_joined_dataset_config()"]
    PARSE --> SESSION["create_spark_session()"]
    SESSION --> QUERY["validate_and_get_query()<br/>(bans DROP, INSERT, etc.)"]
    
    subgraph "Build Dataset Info"
        LOAD1["read_data(spark, path, fmt)<br/>CSV → spark.read.csv()<br/>Parquet → spark.read.parquet()<br/>HDF5 → pandas → spark"]
        LOAD2["Create (DataFrame, alias) tuples"]
    end
    
    QUERY --> LOAD1
    LOAD1 --> LOAD2
    
    subgraph "Prepare Joined Dataset"
        VIEWS["create_temp_views()"]
        SQL["spark.sql(query).cache()"]
        CLEAN["Drop _c0, dropDuplicates(),<br/>drop duplicate columns"]
        DROP["Drop configured drop_columns"]
        WRITE["write_data(df, path, fmt)"]
    end
    
    LOAD2 --> VIEWS
    VIEWS --> SQL
    SQL --> CLEAN
    CLEAN --> DROP
    DROP --> WRITE
    
    subgraph "Remove Identifiers"
        ID["drop configured identifier columns"]
        WRITE2["write_data(df, path, fmt)"]
    end
    
    WRITE --> ID
    ID --> WRITE2
    WRITE2 --> DONE["Joined dataset ready"]
```

**SQL injection protection:** The `joining_query` is validated against banned tokens (`;`, `DROP`, `TRUNCATE`, `ALTER`, `CREATE`, `INSERT`, `UPDATE`, `DELETE`).

---

## Train_DL: Deep Learning Training Details

```mermaid
flowchart TD
    START["Train_DL.execute(config)"]
    
    START --> INIT["init(config)"]
    INIT --> DEVICE["Set device (CPU/GPU)"]
    INIT --> DP["is_private = config.is_private"]
    INIT --> PCFG["privacy_params = config.privacy_params"]
    
    INIT --> DATA["load_data()"]
    DATA --> DSC["create_dataset()<br/>- Tabular: CSV → tensor<br/>- Image: NIfTI/PNG → tensor"]
    DATA --> SPLIT["Train/val/test split<br/>(e.g. 70/20/10)"]
    DATA --> DL["DataLoader(batch_size=8)"]
    
    INIT --> MODEL["load_model()"]
    MODEL --> MT{"model_type?"}
    MT -->|ONNX| ONXX["onnx.load() → ConvertModel"]
    MT -->|Safetensors| SAFE["ModelFactory + st_load()"]
    ONXX --> MDEV["model.to(device)"]
    SAFE --> MDEV
    
    INIT --> OPT2["load_optimizer()"]
    OPT2 --> OPT_NAME["SGD / Adam / ..."]
    OPT2 --> SCHED["Optional: lr_scheduler"]
    
    INIT --> LOSS["load_loss_fn()"]
    LOSS --> LOSS_CFG["LossComposer from config"]
    
    INIT --> PRIV{"is_private?"}
    PRIV -->|Yes| MDP["make_dprivate()"]
    MDP --> DELTA["Clamp delta ≤ 1/N"]
    MDP --> PE2["PrivacyEngine<br/>make_private_with_epsilon()"]
    PE2 --> TRAIN
    
    PRIV -->|No| TRAIN["train()"]
    
    subgraph "Training Loop"
        TLOOP["for epoch in range(total_epochs)"]
        BATCH["for inputs, labels in train_loader"]
        FWD["pred = model(inputs)"]
        LOSS_CALC["loss = loss_fn(pred, labels)"]
        BACK["loss.backward()"]
        STEP["optimizer.step()"]
        LOG["Log loss + epsilon"]
    end
    
    TRAIN --> TLOOP
    TLOOP --> BATCH
    BATCH --> FWD
    FWD --> LOSS_CALC
    LOSS_CALC --> BACK
    BACK --> STEP
    STEP --> LOG
    LOG --> TLOOP
    
    TRAIN --> NP{"is_private?"}
    NP -->|Yes| NP_TRAIN["Train non-private baseline"]
    NP_TRAIN --> SAVE2
    NP -->|No| SAVE2["save_model()"]
    
    SAVE2 --> SAVE_FMT{"model_type?"}
    SAVE_FMT -->|ONNX| ONNX_EXP["torch.onnx.export()"]
    SAVE_FMT -->|Safetensors| ST_SAVE["st_save() → .safetensors"]
    
    SAVE2 --> EVAL["inference_eval()"]
    EVAL --> METRICS["accuracy, confusion_matrix,<br/>f1_score, precision_recall,<br/>roc_auc"]
    
    EVAL --> DONE2["✅ CCR Training complete!"]
```

---

## Pipeline Configuration Reference

### Full Pipeline Config (COVID example)

```json
{
  "pipeline": [
    {
      "name": "SparkJoin",
      "config": {
        "datasets": [
          {
            "id": "uuid-1",
            "provider": "icmr",
            "name": "icmr_test_results",
            "file": "dp_icmr_standardised_anon.csv",
            "mount_path": "/mnt/remote/icmr/"
          }
        ],
        "joined_dataset": {
          "joined_dataset": "/tmp/joined.csv",
          "joining_query": "SELECT ... JOIN ...",
          "drop_columns": ["pii_col_1", "pii_col_2"],
          "identifiers": ["hashed_id_1", "hashed_id_2"]
        }
      }
    },
    {
      "name": "Train_DL",
      "config": {
        "model_type": "onnx",
        "is_private": true,
        "privacy_params": {
          "max_grad_norm": 0.1,
          "epsilon": 1.0,
          "delta": 0.01
        },
        "device": "cpu",
        "batch_size": 8,
        "optimizer": { "name": "SGD", "params": { "lr": 0.0001 } },
        "total_epochs": 1,
        "dataset_config": {
          "type": "tabular",
          "target_variable": "label",
          "preprocessing": { "scaler": "standard" },
          "splits": { "train": 0.7, "val": 0.2, "test": 0.1 }
        },
        "loss_config": {
          "class": "torch.nn.BCELoss",
          "params": { "reduction": "mean" }
        },
        "metrics": ["accuracy", "f1_score", "roc_auc"]
      }
    }
  ]
}
```

### Step Configuration Fields

| Field | Steps | Description |
|---|---|---|
| `datasets[]` | Join | Array of dataset descriptors with `id`, `provider`, `name`, `file`, `mount_path` |
| `joined_dataset` | Join | Output path, SQL query, columns to drop, identifiers to remove |
| `model_type` | Train | `"onnx"` or `"safetensors"` |
| `is_private` | Train | Whether to apply differential privacy |
| `privacy_params` | Train | `epsilon`, `delta`, `max_grad_norm` — the privacy budget |
| `dataset_config` | Train | Dataset type, target variable, splits, preprocessing |
| `loss_config` | Train (DL) | Loss function class and parameters |
| `metrics` | Train | Evaluation metrics to compute after training |
| `optimizer` | Train | Optimizer name and parameters |
| `total_epochs` | Train | Number of training epochs |

---

## Supported Data Formats

```mermaid
flowchart LR
    subgraph Input
        I1["CSV<br/>Tabular data"]
        I2["Parquet<br/>Columnar data"]
        I3["HDF5<br/>Scientific data"]
        I4["NIfTI / PNG<br/>Medical / Image"]
    end

    subgraph Join
        J1["SparkJoin<br/>CSV, Parquet, HDF5"]
        J2["DirectoryJoin<br/>Any (file copy)"]
    end

    subgraph Training
        T1["PyTorch Dataset<br/>→ Tensor"]
        T2["XGBoost DMatrix<br/>→ NumPy"]
    end

    subgraph Output
        O1["ONNX<br/>Portable format"]
        O2["Safetensors<br/>Safe weight format"]
    end

    I1 --> J1
    I2 --> J1
    I3 --> J1
    I4 --> J2
    J1 --> T1
    J1 --> T2
    J2 --> T1
    T1 --> O1
    T1 --> O2
    T2 --> O1

    style O1 fill:#f96,stroke:#333
    style O2 fill:#f96,stroke:#333
```

**Security note:** Pickle-based formats (`.pkl`, `.pt`, `.pth`, `.npy`, `.npz`, `.joblib`) are **not supported** due to remote code execution risks.

**Next:** [Scenarios →](scenarios.md) | [Deployment Guide →](deployment-guide.md)
