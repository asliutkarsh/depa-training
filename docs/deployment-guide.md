# Deployment Guide

This guide covers deploying a training scenario in **two modes**: local (cleartext) and on a **Confidential Clean Room (CCR)** on Azure.

---

## Quick Overview

```mermaid
flowchart TD
    START["Start"] --> PREREQ["1. Install prerequisites"]
    PREREQ --> SIGN["2. Sign electronic contract"]
    SIGN --> RESOURCES["3. Create cloud resources"]
    RESOURCES --> KEYS["4. Import keys with release policy"]
    KEYS --> ENCRYPT["5. Encrypt & upload data"]
    ENCRYPT --> DEPLOY["6. Deploy CCR"]
    DEPLOY --> MONITOR["7. Monitor training"]
    MONITOR --> DOWNLOAD["8. Download & decrypt model"]
    DOWNLOAD --> CLEANUP["9. Clean up resources"]
```

---

## Prerequisites

Before deploying, ensure you have:

```mermaid
flowchart LR
    subgraph "Local Machine"
        PY["Python 3.8+"]
        GO["Go"]
        DOCKER["Docker + compose"]
        AZ["Azure CLI + confcom"]
        GIT["Git"]
    end

    subgraph "Azure Subscription"
        SUB["Active subscription"]
        PERM["Key Vault admin permissions"]
        QUOTA["CPU quota for ACI"]
    end

    subgraph "Contract"
        CS["Contract Service endpoint"]
        CONTRACT["Signed contract + seq no."]
    end

    PY --> AZ
    GO --> AZ
    DOCKER --> AZ
    AZ --> SUB
    SUB --> PERM
    PERM --> QUOTA
    QUOTA --> CONTRACT
```

**See full list:** [Prerequisites →](prereq.md)

---

## Local Development Deployment

For testing with cleartext data (no CCR):

```mermaid
sequenceDiagram
    participant DEV as Developer
    participant PRE as Preprocess
    participant SM as Save Model
    participant TRAIN as Train

    DEV->>PRE: ./deployment/local/preprocess.sh
    Note over PRE: Runs TDP preprocessing scripts<br/>Generates clean datasets
    
    PRE->>SM: ./deployment/local/save-model.sh
    Note over SM: Creates base model<br/>in ONNX/Safetensors format
    
    SM->>TRAIN: ./deployment/local/train.sh
    Note over TRAIN: Runs pipeline_executor.py<br/>with pipeline_config.json
    Note over TRAIN: pytrain /path/to/pipeline_config.json
```

```bash
# From scenario directory
cd scenarios/covid
source export-variables.sh

# Preprocess data
cd deployment/local
./preprocess.sh

# Save base model
./save-model.sh

# Train locally
./train.sh
```

---

## CCR Deployment (Azure)

### Step 1: Build Container Images

```mermaid
flowchart LR
    BUILD["ci/build.sh"] --> TRAIN_IMG["depa-training<br/>(training runtime)"]
    BUILD --> ENCFS_IMG["depa-training-encfs<br/>(encrypted FS sidecar)"]
    TRAIN_IMG --> REGISTRY["Container Registry<br/>(e.g. ispirt.azurecr.io)"]
    ENCFS_IMG --> REGISTRY
```

```bash
# Build images locally
./ci/build.sh

# OR pull pre-built images
export CONTAINER_REGISTRY=ispirt.azurecr.io
./ci/pull-containers.sh
```

### Step 2: Set Up Environment

```bash
# Edit and source the scenario's environment variables
cd scenarios/covid
# Edit export-variables.sh with your Azure values
source export-variables.sh

# Verify variables
echo $AZURE_RESOURCE_GROUP
echo $AZURE_LOCATION
```

### Step 3: Create Cloud Resources

```mermaid
flowchart TD
    subgraph "Azure Setup"
        STOR["1-create-storage-containers.sh<br/>Creates blob storage<br/>for encrypted data"]
        AKV["2-create-akv.sh<br/>Creates HSM-backed<br/>Key Vault"]
    end

    STOR --> STOR_DONE["✅ Storage account + containers<br/>icmrcontainer, cowincontainer,<br/>indexcontainer, modelcontainer,<br/>outputcontainer"]
    AKV --> AKV_DONE["✅ Key Vault with<br/>key release policy bound to<br/>CCR attestation policy"]
```

```bash
cd scenarios/covid/deployment/azure

./1-create-storage-containers.sh
# → Creates: storage account + 5 blob containers

./2-create-akv.sh
# → Creates: HSM-backed Key Vault
```

### Step 4: Sign Contract

```mermaid
sequenceDiagram
    participant USER as You
    participant CS as Contract Service
    participant LEDGER as Contract Ledger

    USER->>CS: Submit contract.json (scenario terms)
    CS->>CS: Validate terms (datasets, keys, epsilon)
    CS->>USER: Present for signature
    USER->>CS: Sign
    CS->>LEDGER: Record on SCITT ledger
    LEDGER-->>USER: Contract sequence number (N)
    Note over USER: Export CONTRACT_SEQ_NO=N
```

Follow instructions in the [contract-service repository](https://github.com/iSPIRT/contract-service).

```bash
export CONTRACT_SEQ_NO=<your-contract-number>
```

### Step 5: Import Keys and Encrypt Data

```mermaid
flowchart TD
    KEYS["3-import-keys.sh<br/>Import data encryption keys<br/>Bind to CCR policy"]
    ENCRYPT["4-encrypt-data.sh<br/>Encrypt all datasets<br/>& base model"]
    UPLOAD["5-upload-encrypted-data.sh<br/>Upload to blob storage"]

    KEYS --> ENCRYPT
    ENCRYPT --> UPLOAD
    UPLOAD --> DONE["✅ Encrypted data in cloud"]
```

```bash
# Import keys with key release policy
./3-import-keys.sh

# Encrypt datasets and model
./4-encrypt-data.sh

# Upload to Azure Blob Storage
./5-upload-encrypted-data.sh
```

**What happens during encryption:**

```mermaid
flowchart LR
    DATA["Cleartext<br/>Data/Model"] --> AES["AES-256<br/>Encryption"]
    KEY["Key from<br/>Key Vault"] --> AES
    AES --> ENC["Encrypted<br/>Blob"]
    ENC --> BLOB2["Azure Blob<br/>Storage"]
```

### Step 6: Deploy CCR

```mermaid
sequenceDiagram
    participant USER as You
    participant ENCFS as encfs Sidecar
   participant CL as Contract Ledger
    participant OPA3 as OPA Policy
    participant FS3 as remotefs
    participant TRAIN3 as Training Runtime

    USER->>ENCFS: deploy.sh -c N -p pipeline_config.json
    Note over ENCFS: Starts ACI with 2 containers
    
    ENCFS->>ENCFS: Load environment variables
    ENCFS->>CL: Fetch contract from ledger
    
    ENCFS->>OPA3: opa eval data.policy.allowed
    OPA3-->>ENCFS: ✅ Allowed
    
    ENCFS->>FS3: remotefs (mount encrypted volumes)
    Note over FS3: Attest → key released from AKV
    
    FS3-->>ENCFS: Volumes mounted at /mnt/remote/{provider}
    ENCFS->>TRAIN3: Write pipeline_config.json
    Note over TRAIN3: pytrain pipeline_config.json
    
    TRAIN3->>TRAIN3: SparkJoin datasets
    TRAIN3->>TRAIN3: Train_DL (DP-SGD)
    TRAIN3->>TRAIN3: Save encrypted output
```

```bash
# Deploy the CCR
./deploy.sh -c $CONTRACT_SEQ_NO -p ../../config/pipeline_config.json
```

### Step 7: Monitor Training

```mermaid
flowchart LR
    MON["az container logs"] --> LOGS["Streaming logs<br/>from depa-training container"]
    LOGS --> COMPLETE["✅ CCR Training complete!"]
    LOGS --> ERROR["❌ Error details"]
```

```bash
# Watch training progress
az container logs \
  --name "depa-training-covid" \
  --resource-group "$AZURE_RESOURCE_GROUP" \
  --container-name depa-training \
  --follow
```

**Look for:** `"CCR Training complete!"` in the logs.

### Step 8: Download Results

```bash
# Download and decrypt the trained model
./6-download-decrypt-model.sh

# Output saved to: scenarios/covid/modeller/output/
```

### Step 9: Clean Up

```mermaid
flowchart TD
    CLEANUP_TYPE{"Cleanup type?"}
    CLEANUP_TYPE -->|"Container only"| CONTAINER["az container delete<br/>Keeps storage + key vault"]
    CLEANUP_TYPE -->|"Full resource group"| RG_DEL["az group delete --yes<br/>Deletes everything"]
    RG_DEL --> PURGE["az keyvault purge<br/>(to free name)"]
```

```bash
# Option 1: Delete only the container
az container delete \
  --name "depa-training-covid" \
  --resource-group "$AZURE_RESOURCE_GROUP" \
  --yes

# Option 2: Delete everything (recommended)
az group delete --name "$AZURE_RESOURCE_GROUP" --yes --no-wait
```

---

## Full Deployment Timeline

```mermaid
gantt
    title CCR Deployment Timeline
    dateFormat  YYYY-MM-DD
    axisFormat  %d

    section Setup
    Install prerequisites           :a1, 0, 1d
    Sign contract                   :a2, after a1, 1d

    section Azure Resources
    Create storage + key vault      :b1, after a2, 1h
    Import keys                     :b2, after b1, 30m

    section Data Preparation
    Encrypt data + model            :c1, after b2, 1h
    Upload to blob storage           :c2, after c1, 30m

    section Training
    Deploy CCR                      :d1, after c2, 10m
    Training (varies by scenario)   :d2, after d1, 2h

    section Cleanup
    Download results                :e1, after d2, 10m
    Delete resources                :e2, after e1, 5m
```

---

## GUI Demo Deployment

The **Flask web UI** (`gui-demo/`) wraps all the above steps in a point-and-click interface:

```mermaid
flowchart TD
    LAUNCH["./launch-demo.sh"] --> WEB["http://localhost:5001"]
    WEB --> LOGIN["Step 1: Azure Login"]
    WEB --> SELECT["Step 2: Select Scenario"]
    WEB --> CONFIG["Step 3: Configure Env Vars"]
    WEB --> CREATE["Step 4: Create Resources"]
    WEB --> IMPORT["Step 5: Import Keys"]
    WEB --> ENCRYPT2["Step 6: Encrypt & Upload"]
    WEB --> DEPLOY2["Step 7: Deploy CCR"]
    WEB --> LOGS["Step 8: Monitor Logs"]
    WEB --> DOWNLOAD2["Step 9: Download Results"]
    WEB --> CLEANUP2["Step 10: Clean Up"]
```

```bash
./launch-demo.sh
# Opens: http://localhost:5001
```

**Next:** [Prerequisites →](prereq.md) | [Scenarios →](scenarios.md)
