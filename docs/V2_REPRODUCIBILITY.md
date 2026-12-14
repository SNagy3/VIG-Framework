# VIG v2 reproducibility
From a clean checkout of research/v2-foundations:
    python -m pip install -e '.[dev,ui]'
    python -m pytest -q
    python -m vig.rebuild --output vig_v2_artifacts
    streamlit run research_ui.py
No manual copying of legacy CSVs is required for v2. The old Code and data directories remain unchanged for historical reproduction. The new driver uses metric definitions, not precomputed outputs, except the explicitly labeled legacy comparison. Run from repo root for the legacy audit. Every generated artifact is included in sha256.txt. GitHub workflow is read-only and does not release or modify main.
The VIG partial export uses the same nominal solar GM as BHCodex and explicit restricted volume prescription. K_norm is null because VIG does not compute exterior dynamics; join only against the same model/parameter/mass conventions before treating it as a complete BHCodex record. No sibling repo mutations.
