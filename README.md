# Edge AI & Multimodal Diagnostic FYP

**Project:** Ternary-Diagnostic (1.58-bit Multimodal Edge Intelligence for Rural Healthcare)  
**Institution:** SEECS, NUST Islamabad  
**Team Members:**
- **Ahmed Ibrahim** (`Ahmed_Ibrahim/`)
- **Furqan Ahmad Basra** (`Furqan_Basra/`)
- **Malik Muhammad Hassaan** (`Malik_Hassaan/`)

---

## Where to start

`Ahmed_Ibrahim/PROJECT_STATUS.md` is the current status of every branch, the dataset sizes, the open issues and which
documents to trust. Research behind the audio and pipeline decisions: `Ahmed_Ibrahim/research/`.

## Repository Structure

Every member works **inside their own folder**. Do not add files at the repository root (the root `project_fyp/`
and `image_pipeline/` layouts on `main` and `image-pipeline` were merged into the folders below on 13 Dec).

```text
.
├── Ahmed_Ibrahim/          # Ahmed: text branch (NHAMCS triage, ternary student), shared engine (implementation/),
│                           #        Mid Defense documents (g2_documents/), project status
├── Furqan_Basra/           # Furqan: audio branch
│   ├── project_fyp/        #   README.md = start here; Understand_furqan_audio_pipline/ = docs and defence Q&A;
│   │                       #   audio_pipeline/ = notebooks, code, verified run outputs
│   ├── datavisulization/   #   audio data and results dashboard (FastAPI)
│   └── previous_docs/ ...  #   earlier proposal decks and documents
├── Malik_Hassaan/
│   └── image_pipeline/     # Hassaan: chest X-ray branch (README.md and results/README.md first)
├── pipeline_explorer/      # interactive explorer of the whole pipeline (HTML)
├── fyp_uni_rules/          # FYDP rules, Mid Defense email and rubric
├── .gitignore              # data, checkpoints (*.pt) and archives are not committed: share them on Drive
└── README.md               # this file
```

Class order differs between branches: audio and X-ray use `Healthy, COPD, Pneumonia(, Others)`; text and the
engine use `normal, pneumonia, COPD, other_respiratory`. Reorder before combining outputs.
