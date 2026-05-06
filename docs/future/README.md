# Future Use Cases & Roadmap

> DEPA Training — Privacy-Preserving Multi-Party AI

## Documents

| Document | Description |
|---|---|
| [**use-cases.md**](use-cases.md) | Deep research: 35+ concrete use cases across 8 verticals with implementation blueprints, config examples, and India-specific policy alignment |
| [**implementation-roadmap.md**](implementation-roadmap.md) | Technical path: 4 phases covering new data connectors, step types, infrastructure enhancements, and model capabilities |

## Quick Summary

**35+ use cases identified** across:
- 🏥 Healthcare & Life Sciences (8): readmission prediction, rare disease mining, brain tumor segmentation, pharmacovigilance, clinical NLP, ABDM benchmarking
- 💰 Financial Services (7): AML detection, credit scoring, UPI fraud, insurance underwriting, AA integration, securities surveillance
- 🌾 Agriculture & Food Security (4): crop yield prediction, pest early warning, soil health ML, agri-insurance fraud
- 📡 Telecommunications (4): churn prediction, 5G anomaly detection, spam detection, Aadhaar fraud
- 🏛️ Public Sector (5): census DP, tax evasion, public health surveillance, education outcomes, smart cities
- 🏭 Manufacturing (3): cross-factory quality, supply chain risk, predictive maintenance
- 🛍️ Commerce (4): demand forecasting, ad attribution, customer 360, ONDC optimization
- 🤖 LLM/NLP (3): domain LLM fine-tuning, legal document analysis, Indic ASR

**12 use cases are 🟢 Ready Now** (config-only changes).  
**12 more need only 🟡 Minor Extensions** (small new `TaskBase` subclasses or data connectors).  
**Priority P0 capabilities:** `LLM_Finetune`, `FuzzyJoin`, `GraphFeatureStep`, Text/TimeSeries data connectors, Fairness metrics.

## Key Insight

DEPA Training's **techno-legal governance** (contract ledger + OPA policy + hardware attestation) is its unique moat. No other open-source privacy-preserving ML framework bridges legal compliance and technical enforcement in a single unified pipeline. This positions it uniquely for India's evolving Digital Public Infrastructure landscape (DEPA, ABDM, AA, ONDC).
