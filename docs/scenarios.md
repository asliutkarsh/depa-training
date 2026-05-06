# Training Scenarios

DEPA Training ships with **5 built-in scenarios** covering diverse use cases — binary classification, image segmentation, multi-class image classification, and tabular ML. Each scenario can be deployed **locally** (cleartext) or inside a **Confidential Clean Room** (encrypted, privacy-preserving).

---

## Scenario Comparison

```mermaid
graph TB
    subgraph "Tabular / Structured"
        COVID["🦠 COVID-19<br/>Binary Classification<br/>3 TDPs | DL | DP"]
        CREDIT["💳 Credit Risk<br/>Binary Classification<br/>4 TDPs | XGBoost | DP"]
    end

    subgraph "Image / Unstructured"
        BRATS["🧠 BraTS<br/>Image Segmentation<br/>4 TDPs | DL | DP"]
        CIFAR["📦 CIFAR-10<br/>Image Classification<br/>1 TDP | DL | No DP"]
        MNIST["🔢 MNIST<br/>Digit Recognition<br/>1 TDP | DL | No DP"]
    end
```

---

## Scenario Details

| Feature | COVID-19 | BraTS | Credit Risk | CIFAR-10 | MNIST |
|---|---|---|---|---|---|
| **Task** | Binary classification | Image segmentation | Binary classification | Multi-class (10) | Multi-class (10) |
| **Training Type** | Deep Learning | Deep Learning | Classical ML (XGBoost) | Deep Learning | Deep Learning |
| **TDPs** | 3 | 4 | 4 | 1 | 1 |
| **Join Method** | Horizontal (Spark SQL) | Vertical (Directory merge) | Horizontal (Spark SQL) | N/A | N/A |
| **Differential Privacy** | ✅ Yes (ε=1.0, δ=0.01) | ✅ Yes | ✅ Yes | ❌ No | ❌ No |
| **Data Format** | CSV | NIfTI / PNG | Parquet | Safetensors | HDF5 |
| **Model Format** | ONNX | Safetensors | JSON (XGBoost) | Safetensors | ONNX |
| **Data Size** | Small | ~500 MB | Small | ~170 MB | ~15 MB |
| **Model Architecture** | MLP (2-layer) | UNet | XGBoost | CNN (4-layer) | CNN (2-layer) |
| **Loss Function** | BCELoss | DiceLoss + CrossEntropy | LogLoss | CrossEntropyLoss | CrossEntropyLoss |

---

## COVID-19 Scenario

**Use case:** Predict COVID-19 test outcomes by joining data from 3 healthcare sources.

```mermaid
flowchart TD
    subgraph "Training Data Providers"
        ICMR["ICMR<br/>Test results<br/>dp_icmr_standardised_anon.csv"]
        COWIN["Cowin<br/>Vaccination data<br/>dp_cowin_standardised_anon.csv"]
        INDEX["Index<br/>Patient records<br/>dp_index_standardised_anon.csv"]
    end

    subgraph "Joining"
        JOIN_QUERY["Spark SQL JOIN on<br/>pk_mobno_hashed"]
        DROP["Drop PII columns<br/>(names, addresses, IDs)"]
    end

    subgraph "Training"
        SPLIT["Train (70%) / Val (20%) / Test (10%)"]
        DP_TRAIN["Differentially Private Training<br/>ε=1.0, δ=0.01"]
        METRICS["Accuracy, F1, ROC-AUC"]
    end

    ICMR --> JOIN_QUERY
    COWIN --> JOIN_QUERY
    INDEX --> JOIN_QUERY
    JOIN_QUERY --> DROP
    DROP --> SPLIT
    SPLIT --> DP_TRAIN
    DP_TRAIN --> METRICS
```

**Pipeline:** `SparkJoin` → `Train_DL`  
**Model:** 2-layer MLP (63→32→2), ONNX format  
**Privacy:** Opacus DP-SGD with ε=1.0, δ=0.01, max_grad_norm=0.1

---

## BraTS Scenario

**Use case:** Brain tumor segmentation from MRI scans, contributed by 4 hospitals.

```mermaid
flowchart TD
    subgraph "TDPs"
        A["Hospital A<br/>MRI Scans"]
        B["Hospital B<br/>MRI Scans"]
        C["Hospital C<br/>MRI Scans"]
        D["Hospital D<br/>MRI Scans"]
    end

    subgraph "Directory Join"
        DJ["Merge all DICOM/NIfTI files<br/>into single directory"]
    end

    subgraph "Training"
        UNET["UNet Segmentation<br/>(MonAI)"]
        DP2["Differential Privacy"]
        LOSS2["DiceLoss + CrossEntropy"]
    end

    A --> DJ
    B --> DJ
    C --> DJ
    D --> DJ
    DJ --> UNET
    UNET --> DP2
    UNET --> LOSS2
```

**Pipeline:** `DirectoryJoin` → `Train_DL`  
**Model:** UNet, Safetensors format  
**Key tech:** MonAI (Medical Open Network for AI)

---

## Credit Risk Scenario

**Use case:** Assess credit risk by joining financial data from multiple institutions.

```mermaid
flowchart TD
    subgraph "TDPs"
        BA["Bank A<br/>Customer data"]
        BB["Bank B<br/>Customer data"]
        BU["Credit Bureau<br/>Credit history"]
        FT["Fintech<br/>Alternative data"]
    end

    subgraph "Joining"
        SPARK["Spark SQL JOIN"]
        CLEAN["Drop PII, deduplicate"]
    end

    subgraph "Training"
        XGB["XGBoost Classifier"]
        DP3["Differential Privacy<br/>(dp-XGBoost)"]
        MET3["Accuracy, F1, AUC"]
    end

    BA --> SPARK
    BB --> SPARK
    BU --> SPARK
    FT --> SPARK
    SPARK --> CLEAN
    CLEAN --> XGB
    XGB --> DP3
    XGB --> MET3
```

**Pipeline:** `SparkJoin` → `Train_XGB`  
**Model:** XGBoost JSON format  
**Data:** Parquet (columnar storage)

---

## CIFAR-10 Scenario

**Use case:** Single-provider image classification benchmark (no joining needed).

```mermaid
flowchart LR
    subgraph "TDP"
        C10["Single Provider<br/>CIFAR-10 images<br/>(.safetensors format)"]
    end

    subgraph "Training"
        CNN["4-layer CNN"]
        NO_DP["No differential privacy"]
    end

    C10 --> CNN
    CNN --> NO_DP
```

**Pipeline:** `Train_DL` (single step, no join)  
**Model:** 4-layer CNN, Safetensors format  
**Data:** ~170 MB, non-PII image data

---

## MNIST Scenario

**Use case:** Single-provider digit recognition benchmark (no joining needed).

```mermaid
flowchart LR
    subgraph "TDP"
        M1["Single Provider<br/>MNIST digits<br/>(HDF5 format)"]
    end

    subgraph "Training"
        CNN2["2-layer CNN"]
        NO_DP2["No differential privacy"]
    end

    M1 --> CNN2
    CNN2 --> NO_DP2
```

**Pipeline:** `Train_DL` (single step, no join)  
**Model:** 2-layer CNN, ONNX format  
**Data:** ~15 MB, HDF5 format

---

## Adding a New Scenario

DEPA Training includes a **scaffolding tool** that auto-generates the full directory structure:

```bash
# 1. Create a scenario config JSON
cat > my-scenario.json << 'EOF'
{
  "scenario_name": "my-scenario",
  "tdps": [
    {
      "name": "provider_a",
      "datasets": [
        {
          "name": "dataset_1",
          "id": "uuid-here",
          "privacy": true,
          "epsilon": 5.0,
          "delta": 0.00001
        }
      ]
    }
  ],
  "training_framework": "Train_DL",
  "join_type": "SparkJoin",
  "model_format": "ONNX"
}
EOF

# 2. Generate scenario boilerplate
cd build-your-own-scenario
./build-scenario.sh my-scenario.json

# 3. Implement preprocessing and model scripts
#    (edit scenarios/my-scenario/src/*.py and ci/Dockerfile.*)

# 4. Customize config files
#    (edit scenarios/my-scenario/config/*.json)

# 5. Deploy locally first, then on CCR
```

**Next:** [Deployment Guide →](deployment-guide.md) | [Prerequisites →](prereq.md)
