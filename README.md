# 🤖 RecruitGen — AI-Powered Recruitment & Candidate Screening System

Five AI models that assist recruiter decision-making, delivered as one Streamlit application.

| # | Model | Files | Purpose |
|---|-------|-------|---------|
| 1 | **Autoencoder** | `models/autoencoder/encoder.h5`, `decoder.h5` | Resume image denoising (Encoder → Latent Space → Decoder) |
| 2 | **CVAE / VAE** | `models/cvae/vae_model.h5`, `vae.weights.h5`, `scaler.json` | Synthetic candidate generation & role-fit analysis |
| 3 | **Transformer V3** | `models/transformer_v3/model.safetensors`, `config.json`, `scaler.json`, `tokenizer/` | 9-feature extraction + role prediction |
| 4 | **GAN** | `models/gan/generator.safetensors`, `discriminator.safetensors`, `config.json`, `metrics.json` | Synthetic candidate profiles for dataset augmentation & testing |
| 5 | **Diffusion** | `models/diffusion/diffusion_unet.safetensors`, `config.json`, `metrics.json` | Resume image enhancement before OCR (conditional DDPM / DDIM) |

```
Input Resume (Image / Text) → Autoencoder → Text Extraction → 9 Features → Transformer V3 → CVAE Role Fit → Top 3 Roles
```

## 📁 Project structure

```
RecruitGen/
├── app.py                          Streamlit application (all pages)
├── requirements.txt                App dependencies
├── requirements-training.txt       Extra dependencies for the training notebooks
├── .streamlit/
│   ├── config.toml                 Theme & server settings
│   ├── secrets.toml                Private keys (never commit — already in .gitignore)
│   └── secrets.toml.example        Template
├── core/
│   ├── auth.py                     SQLite login / sign-up / screening history
│   ├── resume_intelligence.py      Resume reading (all formats) + AI insights
│   └── ui.py                       Styling & UI components
├── models/
│   ├── autoencoder/
│   │   ├── encoder.h5 · decoder.h5 · model_info.json
│   │   ├── autoencoder.py          Inference (tiled denoising) + MSE/PSNR/SSIM
│   │   └── Autoencoder_Training.ipynb
│   ├── cvae/
│   │   ├── vae_model.h5 · vae.weights.h5 · scaler.json
│   │   ├── cvae.py                 Role fit + synthetic candidate generation
│   │   └── CVAE_Training.ipynb
│   ├── transformer_v3/
│   │   ├── model.safetensors · config.json · scaler.json · tokenizer/
│   │   ├── transformer_v3.py       Role prediction
│   │   ├── feature_extractor.py    Rule-based 9-feature extraction
│   │   └── TransformerV3_Training.ipynb
│   └── gan/
│       ├── generator.safetensors · discriminator.safetensors · config.json · metrics.json
│       ├── gan.py                  Conditional WGAN-GP + CandidateGAN inference (used by the app)
│       ├── dataset.py              Kaggle Resume Dataset → 9 features, train/val/test split
│       ├── training.py             WGAN-GP training loop (checkpoint chosen on validation)
│       ├── evaluation.py           Quality, diversity, real-vs-augmented classifier metrics
│       ├── baselines.py            CVAE baseline (same layers as models/cvae) + random oversampling
│       ├── train.py                End-to-end pipeline / CLI: python -m models.gan.train
│       └── GAN_Training.ipynb
├── pdf_downloads/                  Every PDF export (ReportLab)
│   ├── theme.py                    Colours, embedded fonts, text cleaning, styles
│   ├── document.py                 Branded cover header, running header/footer, page numbers
│   ├── components.py               Cards, score rings, charts, chips, tables, images, Markdown
│   ├── analyzer_pdf.py             Resume Analyzer → full screening report
│   ├── autoencoder_pdf.py          Autoencoder → denoising report + clean resume PDF
│   ├── cvae_pdf.py                 CVAE / VAE → role-fit report + synthetic candidates
│   ├── transformer_pdf.py          Transformer V3 → role prediction report
│   ├── assistant_pdf.py            AI Assistant → insights, job match, interview kit, chat
│   └── admin_pdf.py                History / Admin → history, activity, sessions, users, full report
└── sample_data/                    Sample resume image + text
```

## 📄 PDF downloads

Every section can export a branded, print-ready PDF (cover header, KPI cards, score rings, charts,
styled tables and page numbers). PDFs are generated in memory and downloaded straight to the browser —
nothing is stored on the server.

| Section | PDFs |
|---|---|
| Resume Analyzer | Full screening report (all models + AI insights + images + extracted text), clean resume |
| Autoencoder | Denoising report (metrics, before/after, full page), clean resume |
| CVAE / VAE | Role-fit report, synthetic candidates |
| Transformer V3 | Role prediction report |
| AI Assistant | Resume insights, job match, interview kit (with rating boxes), chat transcript |
| History *(admin)* | Screening history |
| Admin Panel *(admin)* | Activity log, login sessions, users, full admin report |

## ▶️ Run locally

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501 → **Sign Up** → **Login**. On first login every model is loaded with a spinner and a
"loaded successfully" notification.

## 🧭 App pages

* **Dashboard** — pipeline overview, model status, screening stats
* **Resume Analyzer** — upload any resume → full end-to-end pipeline
* **Autoencoder** — original vs denoised (scale-matched + detail fusion for sharp text), MSE / PSNR / SSIM, evaluation demo, download
* **CVAE / VAE** — role-fit scores, top 3 roles, complete ranking, synthetic candidate generation
* **Diffusion** — bulk resume processing: a ZIP of up to 100 resumes → Diffusion enhancement → OCR → CSV / Excel
* **GAN Candidate Generator** — job-role selection, synthetic profile generation (every row labelled
  `SYNTHETIC (GAN)`), CSV download, model status, dataset augmentation (fixed count or balance-to-target, optionally
  merged with the real Kaggle train split), evaluation report (real-only vs augmented classifier, quality & diversity,
  CVAE comparison) and optional Groq summaries / explanations
* **Transformer V3** — 9 extracted features, predicted role + confidence, probability chart
* **AI Assistant** — resume insights, job-description match, interview questions, chat
* **History** *(admin only)* — every candidate screened by every recruiter, search, CSV export
* **Admin Panel** *(admin only)* — live overview, full activity log, login / logout sessions with durations,
  per-user drill-down, analytics, CSV exports

### 🛡️ Admin account

The login screen has three tabs: **Login** (recruiters), **Sign Up** and **Admin**. Administrators sign in from
the Admin tab and only see the Admin Panel and History — no AI models are loaded for them. For recruiters the
models load in the background after login, so the app opens instantly.

An administrator is created automatically on first run:

| Username | Password |
|---|---|
| `admin_recruitgen` | `RecruitGen@2026` |

Override with the `RECRUITGEN_ADMIN_USER` / `RECRUITGEN_ADMIN_PASSWORD` environment variables before the first
run when deploying publicly.

**Supported resume files:** PDF (text & scanned), DOCX, DOC, TXT, MD, RTF, ODT, HTML, PNG, JPG, JPEG, WEBP, BMP, TIFF.

## 📓 Training notebooks

Each model folder contains its training notebook (dataset → preprocessing → model → training → evaluation → export).

```bash
pip install -r requirements-training.txt
jupyter notebook
```

Set `QUICK_RUN = True` in the first code cell for a fast end-to-end test run. The Autoencoder and Transformer V3
notebooks also have `FAST_RUN = True` (default): a CPU-friendly reduced training budget (~10 min each). Set it to
`False` for the original full recipe (GPU recommended). Every notebook ends with an evaluation matrix that also scores
the shipped app model in its folder on the same test data.
Notebooks write to an `outputs/` folder next to the notebook; copy the files into the model folder to use them in the app.

### 📦 Bulk Resume Processing (the Diffusion page)

On the **🌫️ Diffusion** page: upload a ZIP with up to 100
PDF / PNG / JPG / JPEG resumes, choose the image enhancement (Diffusion or None) and the OCR engine (local RapidOCR — recommended for batches — or the
existing AI vision OCR), and start. A background queue (`core/bulk.py`) processes the files while the page shows live
progress, the current stage, per-file status and errors, a retry button and a completion message.

* Text PDFs are read directly; scanned pages / images are optionally enhanced, then OCR'd. With *"use the original
  page whenever enhancement lowers OCR quality"* the better-read version is kept; an enhancement that fails or erases
  content always falls back to the original. One bad file never stops the batch.
* Results: **one row per uploaded file** (failed / unsupported files included) — `resume_id, filename, status
  (Success / Partial Success / Failed), extracted_text, error_message, enhancement_method, processing_time_seconds,
  ocr_language` (+ `pages_processed, notes`). Downloads: text CSV, candidate-fields CSV (name, email, phone, skills,
  education, experience — filled only when a clear pattern is found) and an Excel workbook with both sheets. CSVs are
  UTF-8 (with BOM for Excel); cells starting with `= + - @` are neutralised against formula injection.
* Safety: ZIP entries are read in memory and stored under generated names (no path traversal), unsafe paths /
  encrypted / oversized / mismatched-content files are rejected (they still get a row), zip-bomb ratio check,
  per-user batches in `data/bulk/<user>/<batch>/`, auto-deleted after 24 h or with **Delete batch**.
* Limits (in `core/bulk.py → LIMITS`): 100 resumes, 20 MB per file, 200 MB per ZIP, 10 PDF pages.
* Local OCR reads Latin-script languages and Chinese; other scripts (e.g. Hindi, Arabic) are not recognised by the
  bundled RapidOCR models — use the AI vision OCR option for them.

### 🌫️ Diffusion — resume image enhancement (optional)

A conditional diffusion model (DDPM training, DDIM sampling, < 1 M parameters) that restores degraded resume images
before OCR. It runs locally from `models/diffusion/diffusion_unet.safetensors`; the API is only used for the optional
assistant on its page. The Autoencoder stays the default enhancer.

```bash
cd RecruitGen
pip install -r requirements-training.txt
python -m models.diffusion.train        # renders Kaggle PDF pages, trains (~30-45 min on an 8-core CPU)
python -m models.diffusion.evaluate     # held-out CER / WER / PSNR / SSIM / time / memory -> metrics.json
python -m models.diffusion.train --steps 20000 --batch 32 --base 48 --device cuda   # full recipe on a GPU
```

* Clean pages: first page of the Kaggle Resume Dataset PDFs at 150 dpi (needs the dataset — see the GAN section).
  Splits per category and PDF: 240 train / 24 val / 24 test pages in `data/diffusion/`.
* Hardware: tested on CPU (8 threads, 16 GB RAM); CUDA / Apple MPS are detected automatically.
* OCR pipeline: `core.resume_intelligence.enhance_resume_image(image, method, guard)` — `guard=True` keeps the original
  image when local OCR (RapidOCR) reads the enhanced one less confidently. RapidOCR is also the offline fallback of
  `image_to_text` when the AI vision OCR is unavailable.

### 🧪 GAN — Kaggle Resume Dataset

Dataset: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset (`Resume/Resume.csv`: `ID`, `Resume_str`,
`Resume_html`, `Category` — 2,484 resumes, 24 categories). It contains no numerical features; the 9 features are
extracted from the resume text with the app's `feature_extractor.py`.

```bash
cd RecruitGen
pip install -r requirements-training.txt
python -m models.gan.train            # downloads the dataset with kagglehub, trains, evaluates (~4 min on CPU)
python -m models.gan.train --quick    # fast smoke test
python -m models.gan.train --data path/to/Resume.csv   # use a manual download
```

### 🧬 Hybrid GAN + LLM — 5 RecruitGen roles

The Kaggle categories are not the 5 RecruitGen roles, and the Kaggle data has almost no resumes for them, so the
*Hybrid Generator* tab uses a validated GAN + LLM pipeline:

1. The LLM configured in `.streamlit/secrets.toml` `[ai]` (or `AI_API_KEY` / `AI_BASE_URL` / `AI_MODEL`) suggests
   structured profiles per role (title, experience, skills, projects, certifications, education, soft skills), guided by
   patterns from real Kaggle resumes whose job title matches a role.
2. Each suggestion becomes resume text; the app's feature extractor computes the 9 features and the profile is kept only
   if they agree with the suggestion (experience, project / certification counts, education, role evidence) and it is
   not a duplicate → `data/gan_hybrid/llm_seed_profiles.csv`.
3. A 5-role conditional WGAN-GP is trained on the validated seed → `models/gan/hybrid/`.
4. In the app the GAN generates the numbers; plausibility, duplicate, experience-range and skill-preference filters
   decide what is kept; optional AI-assisted descriptions are kept only if they reproduce the GAN numbers.
   Without the AI service (no key, offline, rate limit) generation falls back to GAN-only.

```bash
python -m models.gan.hybrid_train                 # LLM seed (cached in data/llm_cache/) + training + evaluation
python -m models.gan.hybrid_train --stage seed    # only build / extend the seed data
python -m models.gan.hybrid_train --stage train   # retrain from the saved seed data, no API calls
```

`GAN_Hybrid_Training.ipynb` runs the same pipeline with plots. The 5-role training/test data is LLM-generated
(synthetic); the only real check is the small set of Kaggle resumes labelled by their own job title.

Manual download: extract the ZIP to `RecruitGen/data/kaggle_resume/`. If Kaggle asks for authentication, put your API
token in `~/.kaggle/kaggle.json`. `GAN_Training.ipynb` runs the same pipeline step by step (`EXPORT_TO_APP = True`
installs the result into `models/gan/`). The Autoencoder, CVAE and Transformer V3 notebooks have optional
`USE_KAGGLE…` cells (default off, so the shipped weights stay reproducible).

## ☁️ Deploy to Streamlit Community Cloud

1. Push the project to GitHub. `model.safetensors` is ~130 MB, so track it with Git LFS:
   ```bash
   git lfs install
   git lfs track "*.safetensors" "*.h5"
   ```
2. On share.streamlit.io → **New app** → select the repo → main file `app.py`.
3. **Advanced settings → Secrets**: paste the contents of your local `.streamlit/secrets.toml`.
4. Deploy.
