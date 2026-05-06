# Implementation Roadmap for Future Use Cases

> Companion to `use-cases.md` — the concrete technical path to enabling identified use cases

---

## Phase 1: Foundation Enhancements (Weeks 1-4)

### 1.1 Text Data Connector (`dataset_constructor.py`)

**Why:** Unlocks Medical NLP, Legal Document Analysis, and LLM Fine-Tuning use cases.

```python
class TextDataset(BaseDataset):
    """Dataset for text corpora (clinical notes, legal docs, NLP corpus)."""
    
    def __init__(self, config: Dict[str, Any], data_path: str):
        super().__init__(config)
        self.data_path = data_path
        self.text_format = config.get('text_format', 'lines')  # 'lines', 'files', 'jsonl'
        self.tokenizer_config = config.get('tokenizer', {})
        self.max_length = config.get('max_length', 512)
        self._load_and_split_data()
    
    def _load_and_split_data(self):
        if self.text_format == 'files':
            # Load all .txt files from directory
            files = glob(os.path.join(self.data_path, '*.txt'))
            data = [self._load_text(f) for f in files]
        elif self.text_format == 'jsonl':
            # Load JSONL with 'text' and optional 'label' fields
            data = self._load_jsonl(self.data_path)
        elif self.text_format == 'csv_text':
            # CSV with text column(s)
            df = pd.read_csv(self.data_path)
            text_col = self.config.get('text_column', 'text')
            label_col = self.config.get('target_variable', None)
            data = [(row[text_col], row.get(label_col)) for _, row in df.iterrows()]
        
        splits = self._create_splits(data)
        for split_name, split_data in splits.items():
            self.splits_data[split_name] = TextSplitDataset(
                split_data, self.config
            )
```

**Steps:**
1. Add `TextDataset` class to `dataset_constructor.py`
2. Add `TextSplitDataset` with tokenizer integration (HuggingFace tokenizer via ONNX)
3. Add `"type": "text"` to `create_dataset()` dispatch
4. Add test scenario: small clinical notes dataset with PHI labels

**Effort:** 🟡 Minor Extension (~3 days)

---

### 1.2 Time-Series Data Connector (`dataset_constructor.py`)

**Why:** Unlocks UPI Fraud Detection, Predictive Maintenance, Public Health Surveillance, Network Anomaly Detection.

```python
class TimeSeriesDataset(BaseDataset):
    """Dataset for time-series data with sequence windows."""
    
    def __init__(self, config, data_path):
        super().__init__(config)
        self.sequence_length = config.get('sequence_length', 30)
        self.stride = config.get('stride', 1)
        self.target_variable = config.get('target_variable')
        self._load_and_split_data()
    
    def _load_and_split_data(self):
        df = pd.read_csv(self.data_path, parse_dates=[config.get('timestamp_column', 'timestamp')])
        df = df.sort_values(config.get('timestamp_column', 'timestamp'))
        
        # Create sliding windows
        features = df[self.feature_columns].values
        targets = df[self.target_variable].values if self.target_variable else None
        
        X_windows, y_windows = [], []
        for i in range(0, len(features) - self.sequence_length, self.stride):
            X_windows.append(features[i:i+self.sequence_length])
            if targets is not None:
                y_windows.append(targets[i+self.sequence_length])  # predict next step
        
        data = list(zip(X_windows, y_windows)) if targets is not None else X_windows
        splits = self._create_splits(data)
        # Create SplitDataset for each split
```

**Steps:**
1. Add `TimeSeriesDataset` class
2. Add sliding window logic with configurable sequence_length and stride
3. Add `"type": "timeseries"` to dispatch
4. Add test scenario: mock IoT sensor data

**Effort:** 🟡 Minor Extension (~3 days)

---

### 1.3 Multi-Output Regression in `ModelFactory`

**Why:** Unlocks Soil Health Card (N,P,K prediction), Multi-target yield prediction.

**Implementation:** `ModelFactory` already supports arbitrary output shapes. The enhancement is in the loss function and evaluation:
- `LossComposer`: Allow multiple loss terms per output head
- `eval_tools.py`: Support `per_output` metrics

**Steps:**
1. In `dataset_constructor.py`: Allow `target_variable` to be a list `["n", "p", "k"]`
2. In `eval_tools.py`: Add multi-output metric aggregation
3. Test with N,P,K soil health dataset

**Effort:** 🟢 Ready Now (config change only for simple cases)

---

### 1.4 Fairness Metrics in `eval_tools.py`

**Why:** Regulatory requirement for credit scoring, healthcare, and hiring models.

```python
METRIC_REGISTRY.update({
    "disparate_impact": {
        "fn": lambda yp, yt, p, m: _compute_disparate_impact(yp, yt, p, m),
        "output": "scalar",
        "requires_proba": False
    },
    "equal_opportunity": {
        "fn": lambda yp, yt, p, m: _compute_equal_opportunity(yp, yt, p, m),
        "output": "scalar",
        "requires_proba": False
    },
    "equalized_odds": {
        "fn": lambda yp, yt, p, m: _compute_equalized_odds(yp, yt, p, m),
        "output": "scalar",
        "requires_proba": False
    }
})

def _compute_disparate_impact(yp, yt, params, meta):
    """disparate_impact = P(ŷ=1|A=unprivileged) / P(ŷ=1|A=privileged)"""
    sensitive_attr = params.get("sensitive_attribute")
    privileged_value = params.get("privileged_value", 1)
    # ... implementation using aif360 or manual calculation
```

**Steps:**
1. Add `sensitive_attribute` to dataset config (column name for protected attribute)
2. Compute fairness metrics alongside accuracy metrics
3. Add `"fairness_constraints"` to pipeline config that fail training if DI < 0.8
4. Integrate with OPA policy for contractual fairness enforcement

**Effort:** 🟡 Minor Extension (~4 days)

---

## Phase 2: New Step Types (Weeks 5-8)

### 2.1 `LLM_Finetune` Step

**Priority:** P0 — unlocks 5+ use cases across healthcare, legal, government.

**Architecture:**
```
LLM_Finetune.execute(config):
  ├── load_base_llm(model_config.from_pretrained)
  │   ├── HuggingFace → ONNX export (if ONNX)
  │   └── Safetensors direct load (if Safetensors)
  ├── load_data()
  │   └── TextDataset with tokenizer from config
  ├── apply_lora()
  │   └── PEFT LoRA/QLoRA adapters
  ├── make_dprivate()
  │   └── Opacus DP-AdamW with per-sample gradient clipping
  ├── train()
  │   └── Standard fine-tuning loop with DP
  ├── save_adapter()
  │   └── Save only LoRA weights (not full model)
  └── inference_eval()
      └── Perplexity, BLEU, ROUGE, task-specific metrics
```

**Key decisions:**
- LoRA rank (`r`), alpha, dropout: configurable in `model_config`
- DP: per-example gradient clipping, noise multiplier from epsilon/delta
- Memory: 4-bit quantization (bitsandbytes) for models >7B params
- Output: LoRA adapter weights + base model reference (not full weights)

**Dependencies:**
- `peft`, `bitsandbytes`, `accelerate`, `transformers` in training container
- Optional: `trl` for RLHF/DPO

**Steps:**
1. Create `src/train/pytrain/llm_finetune.py`
2. Add huggingface deps to Dockerfile.train
3. Add `LLM_Finetune` to `PipelineExecutor` imports
4. Test with GPT-2/Llama-3-8B on clinical notes

**Effort:** 🟠 Moderate (~2 weeks)

---

### 2.2 `FuzzyJoin` Step

**Why:** Pharmacovigilance, tax evasion, Aadhaar fraud — cases where exact join keys don't exist across silos.

**Architecture:**
```
FuzzyJoin.execute(config):
  ├── load_tdp_datasets()
  │   └── Read CSVs/Parquets via Spark
  ├── blocking_rules()
  │   └── Fast, deterministic blocking (e.g., same first_name_init + year_of_birth)
  ├── comparison()
  │   └── Within each block, compute string similarities (Levenshtein, Jaro-Winkler)
  ├── match_probability()
  │   └── Splink-like Fellegi-Sunter model with EM estimation
  ├── apply_dp_noise()
  │   └── Add Laplace noise to match probabilities (ε budget)
  └── write_joined_dataset()
      └── Output matched pairs with confidence scores
```

**Privacy design:**
- Blocking does NOT consume privacy budget (uses only quasi-identifiers in the clear)
- Similarity computation happens ON encrypted data within the CCR
- DP noise added to final match probabilities
- Contract specifies ε for fuzzy join separately from training ε

**Dependencies:**
- `splink` or `recordlinkage` Python package
- Or lightweight Fellegi-Sunter implementation

**Steps:**
1. Create `src/train/pytrain/fuzzy_join.py`
2. Implement blocking + comparison + EM estimation
3. Add DP noise injection before output
4. Add `FuzzyJoin` to imports
5. Add OPA policy: enforce that fuzzy join doesn't exceed its own ε budget

**Effort:** 🟠 Moderate (~2 weeks)

---

### 2.3 `GraphFeatureStep`

**Why:** AML detection, supply chain risk — graph structure is the primary signal.

**Architecture:**
```
GraphFeatureStep.execute(config):
  ├── load_graph()
  │   └── From joined tabular data (edge list format)
  │   └── nodes = accounts/entities, edges = transactions/shipments
  ├── compute_node_features()
  │   ├── Degree centrality
  │   ├── PageRank
  │   ├── Betweenness centrality
  │   ├── Clustering coefficient
  │   ├── Community (Louvain) assignment
  │   └── Ego-net features (2-hop subgraph stats)
  ├── compute_edge_features()
  │   ├── Edge betweenness
  │   ├── Jaccard coefficient
  │   └── Adamic-Adar index
  ├── join_features()
  │   └── Merge graph features back to original tabular features
  └── write_feature_table()
      └── Output enriched dataset for downstream Train_XGB/Train_DL
```

**Design principle:** `GraphFeatureStep` is a PRE-PROCESSING step, not a model step. It runs before `Train_XGB`/`Train_DL`, so the downstream model gets graph-enriched tabular features.

**Pipeline:**
```json
{
  "pipeline": [
    {"name": "SparkJoin", "config": {...}},
    {"name": "GraphFeatureStep", "config": {
      "node_id_column": "account_id",
      "edge_source_column": "from_account",
      "edge_target_column": "to_account",
      "features": ["degree", "pagerank", "betweenness", "community"]
    }},
    {"name": "Train_XGB", "config": {...}}
  ]
}
```

**Dependencies:**
- `networkx` or `igraph` in training container
- Spark GraphX alternative for large graphs (>10M nodes)

**Steps:**
1. Create `src/train/pytrain/graph_features.py`
2. Add `networkx` to Dockerfile.train
3. Implement features as config-driven list
4. Add `GraphFeatureStep` to imports
5. Test with AML transaction graph

**Effort:** 🟡 Minor (~1 week for networkx; Spark GraphX would be more)

---

### 2.4 `Validate_ONNX` Step

**Why:** ABDM Health AI Benchmarking Platform — validate models without training.

```python
class Validate_ONNX(TaskBase):
    """Inference-only step for model certification on holdout datasets."""
    
    def execute(self, config):
        # 1. Load holdout test dataset (never leaves CCR)
        test_loader = self._load_test_data(config)
        
        # 2. Load submitted model
        onnx_model = onnx.load(config["submitted_model_path"])
        model = ConvertModel(onnx_model, experimental=True)
        
        # 3. Run inference
        all_preds, all_targets = [], []
        for batch in test_loader:
            x, y = batch
            pred = model(x)
            all_preds.append(pred)
            all_targets.append(y)
        
        # 4. Compute metrics
        metrics = compute_metrics(np.array(all_preds), np.array(all_targets), config=config)
        
        # 5. Sign and return certification report
        signed_report = sign_certification(metrics, config["model_id"])
        save_certification(signed_report, config["output_path"])
```

**Steps:**
1. Create `src/train/pytrain/validate_onnx.py`
2. Add attestation signing (hash of model + hash of metrics)
3. Add `Validate_ONNX` to imports
4. Add OPA policy: validate that submitted model matches contract terms

**Effort:** 🟢 Ready Now (~2 days — mostly orchestration)

---

## Phase 3: Infrastructure (Weeks 9-12)

### 3.1 Multi-Cloud CCR Support

**Priority:** P1 — essential for cross-border use cases and avoiding vendor lock-in.

| Cloud | Technology | Status |
|---|---|---|
| **Azure** | AMD SEV-SNP + ACI + AKV | ✅ Implemented |
| **AWS** | Nitro Enclaves + ECS + KMS | 🔴 Not started |
| **GCP** | Confidential VMs + Cloud Run + Cloud KMS | 🔴 Not started |

**Approach:** Abstract the encrypted filesystem sidecar into a cloud-agnostic interface:

```
encfs/
├── core/
│   ├── policy_engine.sh    (OPA eval — same everywhere)
│   ├── contract_client.sh  (SCITT fetch — same everywhere)
│   └── mount_orchestrator.sh (dispatches to cloud-specific mount)
├── azure/
│   ├── encfs_azure.sh      (current implementation)
│   └── remotefs_azure
├── aws/
│   ├── encfs_aws.sh        (new — Nitro-specific)
│   └── nitro_enclave_image
└── gcp/
    ├── encfs_gcp.sh        (new — Confidential VM-specific)
    └── shielded_vm_config
```

**Steps:**
1. Extract common encfs logic (policy eval, contract fetch) into `core/`
2. Implement AWS variant using Nitro Enclaves SDK + KMS key policies
3. Implement GCP variant using Confidential VM attestation
4. Test cross-cloud scenario (data in Azure, training in AWS)

**Effort:** 🔴 Major (~1 month per cloud)

---

### 3.2 GPU Support for CCR Training

**Why:** LLM fine-tuning and large image models (UNet, ViT) require GPUs.

**Current state:** DEPA Training containers are CPU-only. Azure ACI supports GPU SKUs.

**Implementation:**
1. Add CUDA-enabled base image: `nvidia/cuda:12.1-runtime-ubuntu22.04`
2. Add GPU container SKU to deployment scripts (`--cpu 4 --memory 16 --gpu 1`)
3. Ensure Opacus works with GPU tensors (tested — works with DataLoader `pin_memory=True`)
4. Key challenge: GPU attestation in SEV-SNP — AMD SEV supports GPU attestation since MI300

**Effort:** 🟠 Moderate (~1 week for Dockerfile + Azure deployment; GPU attestation research ongoing)

---

### 3.3 Observability & Monitoring

**Current state:** Basic `print()` statements in training loop.

**Enhancements:**
1. Structured logging (JSON format with timestamps, epsilon tracking, loss)
2. Prometheus metrics endpoint in training container:
   - `training_loss` gauge (per epoch)
   - `validation_loss` gauge (per epoch)
   - `epsilon_spent` gauge (cumulative)
   - `gradient_norm` histogram
   - `step_duration_seconds` histogram
3. Distributed tracing for multi-step pipelines (trace each step's duration)
4. Health check endpoint for liveness/readiness probes

**Implementation:**
```python
# In dl_train.py, replace print() with structured logger
import structlog
logger = structlog.get_logger()

# Add prometheus_client metrics
from prometheus_client import Gauge, Histogram, start_http_server
training_loss = Gauge('depa_training_loss', 'Training loss', ['epoch', 'is_private'])
epsilon_spent = Gauge('depa_epsilon_spent', 'Cumulative epsilon spent')

# Start metrics server on port 9090
start_http_server(9090)
```

**Steps:**
1. Add `structlog` + `prometheus_client` to requirements
2. Instrument all pipeline steps
3. Add to Dockerfile.train
4. Document in deployment guide

**Effort:** 🟡 Minor (~1 week)

---

### 3.4 Consent Artefact Integration

**Why:** AA ecosystem (14 licensed AAs, 150+ FIPs, 400+ FIUs) and ABDM HIE-CM provide the legal consent layer. DEPA Training should consume consent artefacts as inputs.

**Architecture:**
```
Citizen App → AA/HIE-CM → consent artefact (signed JSON)
                              ↓
                  DEPA Training contract.json
                  (references consent artefact ID)
                              ↓
                  encfs.sh: Fetch consent, verify signature
                              ↓
                  OPA policy: consent.valid && consent.covers_all_datasets
                              ↓
                  Train: only data covered by consent is joined
```

**New OPA policy rule:**
```rego
valid_consent if {
    input.consent.artefact_id == data.contract.consent_reference
    input.consent.status == "ACTIVE"
    input.consent.purpose == data.contract.purpose
    count({d | d = input.consent.datasets[_]}) == count(data.datasets)
    
    # Every dataset in the pipeline must be covered by consent
    every dataset in data.datasets {
        dataset.dataset_id == input.consent.datasets[_].dataset_id
    }
}
```

**Steps:**
1. Define consent artefact JSON schema (AA-compatible)
2. Add consent verification to encfs.sh
3. Add consent rules to policy.rego
4. Test with AA sandbox

**Effort:** 🟠 Moderate (~2 weeks, requires AA sandbox access)

---

## Phase 4: Advanced Models (Weeks 13-16)

### 4.1 Sequence Models in `ModelFactory`

**Why:** Time-series (UPI fraud, predictive maintenance) and NLP (LLM fine-tuning, clinical notes).

**Implementation:**
```json
{
  "model_config": {
    "layers": {
      "lstm": {
        "class": "nn.LSTM",
        "params": {"input_size": "$in_features", "hidden_size": 128, "num_layers": 2, "batch_first": true}
      },
      "classifier": {
        "class": "nn.Linear",
        "params": {"in_features": 128, "out_features": 1}
      }
    },
    "forward": [
      {"input": ["x"], "ops": ["lstm"], "output": ["lstm_out", "hidden"]},
      {"input": [["lstm_out", -1]], "ops": ["classifier", "torch.sigmoid"], "output": "logits"}
    ]
  }
}
```

**Current limitation:** `ModelFactory` doesn't handle multi-output returns (LSTM returns (output, (h_n, c_n))). Enhancement needed:
- Allow `output` to be a list of names for unpacking tuple returns
- Allow indexing with negative indices in input specs: `["lstm_out", -1]` means "take last timestep"

**Effort:** 🟠 Moderate (~1 week for ModelFactory enhancement)

---

### 4.2 Graph Neural Networks

**Why:** Supply chain risk, AML (graph-native models outperform feature-engineered graphs).

**Implementation:**
```json
{
  "model_config": {
    "layers": {
      "gcn1": {"class": "torch_geometric.nn.GCNConv", "params": {"in_channels": "$in_features", "out_channels": 64}},
      "gcn2": {"class": "torch_geometric.nn.GCNConv", "params": {"in_channels": 64, "out_channels": 32}},
      "classifier": {"class": "nn.Linear", "params": {"in_features": 32, "out_features": 1}}
    },
    "forward": [
      {"input": [["x", "edge_index"]], "ops": ["gcn1", "F.relu", "gcn2", "F.relu"], "output": "embeddings"},
      {"input": [["embeddings"]], "ops": ["classifier", "torch.sigmoid"], "output": "logits"}
    ]
  }
}
```

**Dependencies:**
- `torch_geometric` or `dgl` in training container
- `GraphDataset` data connector (extends `Dataset` with edge_index)

**Effort:** 🟠 Moderate (~2 weeks for GNN data connector + ModelFactory support)

---

### 4.3 Survival Analysis Support

**Why:** Insurance underwriting, healthcare (time-to-event prediction).

**Implementation:**
- New loss function: Cox PH loss (already supported via `LossComposer` if `monai.losses` has it)
- New metric: C-index (concordance index)
- New model output: risk score (not probability)

**Steps:**
1. Add `CoxPHLoss` to loss registry
2. Add `c_index` metric to `METRIC_REGISTRY`
3. Ensure dataset has time + event columns

**Effort:** 🟡 Minor (~3 days)

---

## Appendix: Container Image Dependency Map

```
depa-training (training runtime):
├── PyTorch 2.x + torchvision          ✅ present
├── Opacus 1.5.3                        ✅ present
├── PySpark                             ✅ present
├── XGBoost + dp-XGBoost               ✅ present
├── scikit-learn                        ✅ present
├── ONNX + onnx2pytorch                ✅ present
├── safetensors                         ✅ present
├── MonAI 1.4.0                         ✅ present
├── OpenCV + Pillow                     ✅ present
├── h5py + pyarrow                      ✅ present
│
├── [NEW] transformers + peft           🔜 Phase 2.1
├── [NEW] bitsandbytes                  🔜 Phase 2.1
├── [NEW] accelerate                    🔜 Phase 2.1
├── [NEW] networkx                      🔜 Phase 2.3
├── [NEW] structlog                     🔜 Phase 3.3
├── [NEW] prometheus_client             🔜 Phase 3.3
├── [NEW] torch_geometric               🔜 Phase 4.2
│
└── [BLOCKED] nvidia/cuda base image    🔜 Phase 3.2

depa-training-encfs (encrypted FS sidecar):
├── cryptsetup + fuse                   ✅ present
├── azmount, remotefs                   ✅ present
├── pyscitt                             ✅ present
├── OPA v0.53.0                         ✅ present
├── policy.rego                         ✅ present
└── encfs.sh                            ✅ present
```

---

## Estimated Timeline

```
Week 1-4   ████████  Phase 1: Foundation (Text, TimeSeries, Fairness, Multi-output)
Week 5-8   ████████  Phase 2: New Steps (LLM_Finetune, FuzzyJoin, GraphFeature, Validate_ONNX)
Week 9-12  ████████  Phase 3: Infrastructure (Multi-Cloud, GPU, Observability, Consent)
Week 13-16 ████████  Phase 4: Advanced Models (Sequence, GNN, Survival)
Week 17+   ████████  P3: Streaming, Federated Averaging, Genomic PRS
```

**Total effort:** ~4 months to unlock 30+ use cases at P0/P1 readiness.
