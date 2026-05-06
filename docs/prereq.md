# Prerequisites

This document lists all tools, accounts, and resources required to use DEPA Training. Requirements are grouped by category.

---

## System Requirements

- **OS:** Linux (Ubuntu 20.04 / 22.04 / 24.04 tested), or Windows with WSL 2
- **Architecture:** x86_64 (AMD64)
- **RAM:** Minimum 8 GB (16 GB+ recommended)
- **Disk:** Minimum 64 GB free space
- **Internet:** Required for pulling containers, installing packages, and Azure operations

---

## Required Tools

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.8+ | Training runtime, preprocessing scripts |
| pip | Latest | Python package installation |
| Go | 1.19+ | Building confidential sidecar containers |
| make | Any | Build automation |
| jq | Latest | JSON processing in shell scripts |
| Docker | Latest | Building and running container images |
| docker-compose | Latest | Multi-container orchestration |
| Git | Latest | Repository management |

### Python Packages

Installed automatically when building the training container:
- PyTorch + torchvision (CPU)
- PySpark / Pandas
- Opacus 1.5.3 (differential privacy)
- ONNX + onnx2pytorch + onnxscript
- scikit-learn, scipy, matplotlib
- XGBoost + dp-XGBoost
- safetensors, h5py, pyarrow
- OpenCV, Pillow, MonAI 1.4.0

---

## Azure Requirements

### Azure Subscription
- Active Azure subscription with sufficient credits
- Ability to deploy resources in the chosen region

### Required Azure Resource Providers
- Microsoft.ContainerInstance
- Microsoft.KeyVault
- Microsoft.Storage

### Required Permissions
- Key Vault: admin-level access to import keys
- Storage: ability to create containers and upload blobs
- Container Instances: ability to deploy containers
- Resource Groups: ability to create and delete

### Azure CLI
- Azure CLI installed
- Azure CLI extension: `confcom` (for confidential computing policy generation)

---

## Contract Service

| Item | Details |
|------|---------|
| Contract Service | URL of a running [contract-service](https://github.com/iSPIRT/contract-service) instance |
| Signed Contract | Electronic contract signed for your scenario |
| Contract Sequence No. | Number received after contract signing |
| SCITT Trust Store | Service parameters for contract ledger verification |

---

## External Dependencies (Git Submodules)

These are fetched automatically when you clone with `--recursive`:
- [confidential-sidecar-containers](https://github.com/microsoft/confidential-sidecar-containers) — Azure confidential computing tools (azmount, remotefs, get-snp-report)
- [contract-ledger](https://github.com/kapilvgit/contract-ledger) — SCITT-based contract ledger Python client (pyscitt)

---

## Optional: Codespaces

If using [GitHub Codespaces](https://github.com/codespaces), the repository includes a `.devcontainer/devcontainer.json` that installs all dependencies automatically. Allocate at least 8 vCPUs and 64 GB disk.

```bash
git submodule update --init --recursive
```

---

## Summary Checklist

```mermaid
flowchart TD
    START["Before you begin"] --> CHK_OS["✅ Linux or WSL2"]
    CHK_OS --> CHK_PYTHON["✅ Python 3.8+"]
    CHK_PYTHON --> CHK_DOCKER["✅ Docker"]
    CHK_DOCKER --> CHK_GO["✅ Go 1.19+"]
    CHK_GO --> CHK_AZ["✅ Azure CLI + confcom"]
    CHK_AZ --> CHK_SUB["✅ Azure subscription with permissions"]
    CHK_SUB --> CHK_CONTRACT["✅ Signed contract + seq no."]
    CHK_CONTRACT --> DONE["✅ Ready to deploy"]
```
