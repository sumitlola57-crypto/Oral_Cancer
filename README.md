# 🦷 Sentry — AI-Assisted Oral Health Screening

> **Catch it early, while it’s still simple.**
>
> Sentry is an AI-assisted oral health screening platform that combines **computer vision, clinical risk factors, explainable AI, and a guided assistant** to identify oral lesions that may warrant professional evaluation.

![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square)
![TensorFlow](https://img.shields.io/badge/Model-TensorFlow%20%7C%20MobileNetV2-FF6F00?style=flat-square)
![Grad-CAM](https://img.shields.io/badge/XAI-Grad--CAM-green?style=flat-square)
![Groq](https://img.shields.io/badge/LLM-Groq-blueviolet?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square)
![Status](https://img.shields.io/badge/Status-Hackathon%20MVP-brightgreen?style=flat-square)

> ⚠️ **Important:** Sentry is a screening and educational tool, **not a diagnostic system**. It cannot confirm or rule out oral cancer and should never replace examination by a qualified healthcare professional.

---

## 🌟 What is Sentry?

Sentry is designed around a simple idea:

**Turn uncertainty into an actionable next step.**

A user can upload an image of an oral lesion and answer a short risk questionnaire. Sentry analyzes both signals independently and combines them into a screening score.

The platform then provides:

* 🧠 AI-powered image analysis
* 📋 Clinical risk-factor assessment
* 🔥 Grad-CAM visual explanations
* 🎯 Combined risk stratification
* 📄 Doctor-ready PDF reporting
* 💬 Guardrailed AI assistance
* 🗺️ Nearby-care discovery
* 🔒 Privacy-focused image processing

The goal is **early awareness and appropriate referral**, not diagnosis.

---

# 🎯 The Problem

Oral cancer can become significantly harder to treat when detected at an advanced stage. Yet many potentially concerning oral changes are ignored because people may not know:

* What symptoms are concerning
* How long a lesion should be monitored
* Which risk factors increase concern
* When they should see a dentist or ENT specialist
* Where to seek appropriate care

In many high-burden regions, including parts of South and Southeast Asia, tobacco, smokeless tobacco, areca nut, and related exposures contribute substantially to oral-health risk.

### The gap

```text
Unusual lesion
      ↓
"I'll wait and see."
      ↓
Symptoms persist
      ↓
Delayed consultation
      ↓
Potentially later detection
```

### Sentry's approach

```text
Unusual lesion
      ↓
📷 Image + 📋 Risk factors
      ↓
🤖 AI-assisted screening
      ↓
🔥 Explainable result
      ↓
🎯 Risk level + clear next step
      ↓
👨‍⚕️ Professional evaluation when appropriate
```

---

# 💡 The Solution

Sentry uses a **dual-signal screening pipeline**.

| Signal                | Purpose                                  | Contribution |
| --------------------- | ---------------------------------------- | -----------: |
| 🧠 Image Classifier   | Analyzes the uploaded oral image         |      **70%** |
| 📋 Risk Questionnaire | Evaluates selected clinical risk factors |      **30%** |

The two signals are calculated independently before being combined.

### Why two signals?

An image alone does not capture a person's complete risk context.

Likewise, questionnaire answers cannot determine what a lesion looks like.

Sentry therefore combines:

> **What the image looks like + What the user's reported risk factors indicate**

This produces a more informative screening signal than either component alone.

---

# 🏗️ System Architecture

```mermaid
flowchart TD
    U[👤 User]

    U --> FE[🌐 Web Frontend]

    FE -->|Image + Questionnaire| API[⚡ FastAPI Backend]

    API --> CNN[🧠 MobileNetV2 Classifier]
    API --> QS[📋 Risk Questionnaire Engine]

    CNN --> PRE[🖼️ Image Preprocessing]
    PRE --> PRED[🎯 Image Prediction]

    PRED --> GC[🔥 Grad-CAM]
    PRED --> IMG[📊 Image Risk Score]

    QS --> QScore[📊 Questionnaire Score]

    IMG --> FUSE((⚖️ 70/30 Fusion))
    QScore --> FUSE

    FUSE --> RISK[🎯 Overall Risk Level]

    RISK --> FE

    FE --> PDF[📄 PDF Report]
    FE --> CHAT[💬 Ask Sentry]
    FE --> MAP[🗺️ Clinic Finder]

    CHAT --> LLM[🤖 Groq LLM]
```

---

# 🧠 AI Pipeline

## 1. Image Upload

The user provides an image of the area of concern.

Sentry processes the image in memory and prepares it for the trained model.

```text
Uploaded Image
      ↓
Resize
      ↓
224 × 224
      ↓
Normalization
      ↓
MobileNetV2
      ↓
Prediction
```

---

## 2. MobileNetV2 Classifier

The image model uses **MobileNetV2** as the CNN backbone.

MobileNetV2 is suitable for an MVP because it provides a strong balance between:

* Inference speed
* Model size
* Computational efficiency
* Transfer-learning capability

The trained model outputs a prediction used to derive an image-based screening probability.

> The model's probability should be interpreted as a **model score**, not as a clinically validated probability that a person has cancer.

---

# 🔥 Explainable AI — Grad-CAM

Sentry doesn't simply return:

> **"High risk."**

It also attempts to show:

> **"These regions contributed most strongly to the model's prediction."**

Grad-CAM generates a visual heatmap over the original image.

```text
Original Image
      ↓
CNN Prediction
      ↓
Relevant Feature Activations
      ↓
Grad-CAM
      ↓
🔥 Heatmap Overlay
```

### Why this matters

Explainability helps:

* Users understand the AI output
* Developers inspect model behavior
* Researchers identify potential model failure modes
* Clinicians better understand what the model focused on

⚠️ **Grad-CAM is not a medical confirmation of a lesion.** A highlighted region does not mean that the region is cancerous.

---

# 📋 Clinical Risk Questionnaire

Sentry supplements image analysis with eight selected risk factors.

| Factor                       | Weight |
| ---------------------------- | -----: |
| Tobacco use                  |   0.25 |
| Gutka / paan / areca nut use |   0.25 |
| Lesion pain or bleeding      |   0.15 |
| Lesion persisting 3+ weeks   |   0.15 |
| Regular alcohol use          |   0.10 |
| Difficulty swallowing        |   0.10 |
| Family history               |   0.10 |
| Age 40+                      |   0.10 |

The questionnaire produces a normalized screening score.

### Example

A user reporting:

* Tobacco use
* Gutka/areca-nut exposure
* Persistent lesion
* Pain or bleeding

would receive a higher questionnaire score than someone reporting none of these factors.

---

# ⚖️ Risk Fusion

Sentry combines the two signals using:

```text
Overall Score =
    (0.7 × Image Score)
  + (0.3 × Questionnaire Score)
```

### Example

If:

```text
Image score          = 0.80
Questionnaire score  = 0.40
```

Then:

```text
Overall =
(0.7 × 0.80) + (0.3 × 0.40)

= 0.56 + 0.12

= 0.68
```

The resulting screening score falls into the **high-risk screening band**.

> These weights and thresholds are currently engineering choices for the hackathon MVP and **have not been clinically validated**.

---

# 🎯 Screening Bands

| Level         |         Score | Suggested Next Step                                                     |
| ------------- | ------------: | ----------------------------------------------------------------------- |
| 🟢 **Low**    | `0.00 – 0.24` | Monitor and seek professional advice if the concern persists or changes |
| 🟠 **Medium** | `0.25 – 0.49` | Consider evaluation by a dentist/ENT professional                       |
| 🔴 **High**   | `0.50 – 1.00` | Seek professional evaluation promptly                                   |

### Why sensitive thresholds?

For an early-screening prototype, Sentry intentionally favors **caution**.

A screening result should encourage appropriate evaluation rather than provide false reassurance.

However:

> **A high score does not mean cancer, and a low score does not rule cancer out.**

---

# 💬 Ask Sentry

Sentry includes a conversational assistant powered by a Groq-hosted LLM.

The assistant is designed to:

* Explain the screening result
* Explain individual risk factors
* Explain what Grad-CAM means
* Answer general oral-health questions
* Explain recommended next steps
* Reinforce the need for professional evaluation

### Safety Guardrails

The assistant must **not**:

* Diagnose cancer
* Confirm that a lesion is benign
* Override the screening result
* Recommend cancer treatment
* Pretend to be a doctor
* Provide false certainty

Instead, it should use language such as:

> "This result suggests that professional evaluation may be appropriate."

rather than:

> "You have oral cancer."

---

# 📄 Two-Audience PDF Report

Sentry can generate a doctor-ready screening report designed for two audiences.

### 👤 Patient Section

Contains:

* Screening result
* Simple explanation
* Main contributing factors
* Recommended next step
* Safety disclaimer

### 👨‍⚕️ Professional Section

Contains:

* Image-model score
* Questionnaire score
* Composite score
* Risk band
* Model information
* Threshold configuration
* Contributing factors
* Grad-CAM visualization

This allows the same report to communicate with both **non-technical users and healthcare professionals**.

---

# 🗺️ Clinic Finder

When the screening result indicates that professional evaluation may be appropriate, Sentry can direct users toward nearby healthcare facilities.

The intended flow is:

```text
Screening Result
      ↓
Professional evaluation recommended
      ↓
📍 Location-based search
      ↓
🏥 Nearby healthcare facilities
      ↓
User chooses where to seek care
```

Sentry does not select a medical diagnosis or guarantee the suitability of any facility.

---

# 🔒 Privacy by Design

Privacy is a core design principle.

### Image handling

```text
User Image
    ↓
FastAPI
    ↓
In-memory processing
    ↓
Model inference
    ↓
Result
    ↓
Image discarded
```

The MVP is designed so that uploaded images are **not intentionally persisted as part of normal inference**.

### Important production consideration

Before real-world deployment, the system would require a formal privacy and security review covering:

* Personal data
* Medical information
* Logs
* Temporary files
* Browser storage
* Third-party LLM requests
* Cloud infrastructure
* Access control
* Data retention policies

---

# 📡 API Reference

| Method | Endpoint      | Purpose                     |
| ------ | ------------- | --------------------------- |
| `GET`  | `/`           | Backend health check        |
| `POST` | `/predict`    | Image-only prediction       |
| `POST` | `/risk-score` | Questionnaire-only scoring  |
| `POST` | `/screen`     | Complete combined screening |
| `POST` | `/chat`       | Context-aware AI assistant  |

---

## `/screen`

The primary screening endpoint accepts:

```text
Image
+
Questionnaire Answers
```

and returns:

```json
{
  "image_prediction": {
    "predicted_class": "cancer",
    "confidence": 0.897,
    "cancer_probability": 0.897,
    "risk_level": "high",
    "heatmap_image": "data:image/png;base64,..."
  },
  "questionnaire_result": {
    "risk_score": 0.4,
    "risk_level": "medium",
    "contributing_factors": [
      "Tobacco use",
      "Lesion persisting 3+ weeks"
    ]
  },
  "overall_risk_score": 0.748,
  "overall_risk_level": "high",
  "disclaimer": "This is an AI-assisted screening result, not a medical diagnosis."
}
```

---

# 📁 Project Structure

```text
oral-cancer-screening/
│
├── index.html
│   └── Frontend, screening flow, report UI and assistant
│
├── main.py
│   └── FastAPI backend, inference, scoring, Grad-CAM and LLM integration
│
├── oral_cancer_model.keras
│   └── Trained MobileNetV2-based classifier
│
├── class_indices.json
│   └── Model class mapping
│
├── requirements.txt
│   └── Python dependencies
│
├── .env
│   └── Local environment variables / API keys
│
└── README.md
    └── Project documentation
```

---

# 🚀 Getting Started

## Prerequisites

Install:

* Python **3.9+**
* Git
* A modern web browser

You also need:

```text
oral_cancer_model.keras
class_indices.json
```

placed alongside `main.py`.

---

## 1. Clone the Repository

```bash
git clone <your-repo-url>
cd oral-cancer-screening
```

---

## 2. Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Configure the AI Assistant

Create a `.env` file:

```env
GROQ_API_KEY=gsk_your_api_key_here
```

**Never commit `.env` or API keys to GitHub.**

Add this to `.gitignore`:

```gitignore
.env
venv/
__pycache__/
*.pyc
```

---

## 5. Start FastAPI

```bash
uvicorn main:app --reload --port 8000
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

---

## 6. Open the Frontend

Open:

```text
index.html
```

in your browser.

For a production-style local setup, you can also serve the frontend through a local HTTP server instead of opening the file directly.

---

# 🧪 Model Evaluation

A major next step for Sentry is rigorous evaluation on data that was **not used during training**.

Recommended metrics include:

| Metric               | Why it matters                               |
| -------------------- | -------------------------------------------- |
| Sensitivity / Recall | Ability to identify positive cases           |
| Specificity          | Ability to avoid unnecessary false positives |
| Precision            | Reliability of positive predictions          |
| F1 Score             | Balance between precision and recall         |
| ROC-AUC              | Overall discrimination                       |
| Confusion Matrix     | Detailed error analysis                      |

For a screening application, sensitivity/recall is particularly important, but it should **never be optimized in isolation**.

### Required validation

Before any clinical use, the model should be evaluated using:

* Held-out test data
* Patient-level separation
* Diverse image sources
* Different acquisition conditions
* Appropriate class balance analysis
* External validation data

---

# 🧪 Current MVP vs Production System

| Area           | Hackathon MVP               | Production Requirement               |
| -------------- | --------------------------- | ------------------------------------ |
| Model          | MobileNetV2                 | Clinical validation + robust model   |
| Dataset        | Training/validation dataset | Multi-center external dataset        |
| Explainability | Grad-CAM                    | Human-factor validated explanation   |
| Risk fusion    | Fixed 70/30 formula         | Clinically validated calibration     |
| Privacy        | In-memory design            | Formal security/privacy architecture |
| Assistant      | Guardrailed LLM             | Extensive safety evaluation          |
| Clinic finder  | Location search             | Verified healthcare directory        |
| Language       | English                     | Regional multilingual support        |
| Validation     | Prototype testing           | Prospective clinical validation      |
| Regulation     | Educational MVP             | Regulatory assessment                |

---

# 🛡️ Responsible AI

Sentry follows several principles for responsible AI development.

### 1. Never a diagnosis

The system reports a **screening signal**, not a diagnosis.

### 2. Human oversight

Healthcare professionals remain responsible for clinical assessment and diagnosis.

### 3. Explainability

Grad-CAM provides visibility into image regions associated with the model prediction.

### 4. Conservative communication

The system avoids unnecessary certainty and encourages professional evaluation when appropriate.

### 5. LLM guardrails

The assistant cannot:

* Diagnose
* Prescribe
* Override model results
* Replace professional advice

### 6. Privacy

Images are designed to be processed without intentional long-term server-side storage.

### 7. Transparent scoring

The questionnaire weights and fusion formula are explicitly documented.

---

# ⚠️ Limitations

Sentry currently has important limitations.

### Dataset limitations

Model performance depends heavily on the quality, diversity, labeling accuracy, and representativeness of the training data.

### Image limitations

Poor lighting, blur, camera quality, image angle, occlusion, and unrelated objects may affect predictions.

### Clinical limitations

The system does not perform:

* Physical examination
* Biopsy
* Histopathological analysis
* Laboratory testing
* Complete clinical assessment

### Risk-score limitations

The questionnaire is a simplified engineering model and is **not a clinically validated risk calculator**.

### LLM limitations

LLMs can generate incorrect or incomplete information. Guardrails reduce risk but cannot guarantee perfect responses.

---

# 🗺️ Roadmap

## Phase 1 — MVP

* [x] MobileNetV2 image classifier
* [x] FastAPI backend
* [x] Questionnaire scoring
* [x] 70/30 risk fusion
* [x] Grad-CAM
* [x] PDF reporting
* [x] AI assistant integration
* [x] Privacy-first image processing
* [x] Screening disclaimer

## Phase 2 — Validation

* [ ] Independent held-out test dataset
* [ ] Sensitivity / specificity analysis
* [ ] ROC-AUC evaluation
* [ ] Calibration analysis
* [ ] Error analysis
* [ ] External dataset validation
* [ ] Bias and subgroup evaluation

## Phase 3 — Real-World Pilot

* [ ] Collaboration with dental colleges
* [ ] Collaboration with oral-health organizations
* [ ] Clinician feedback
* [ ] Prospective screening study
* [ ] Usability testing
* [ ] Multilingual interface

## Phase 4 — Production

* [ ] Mobile/PWA experience
* [ ] Secure authentication
* [ ] Verified healthcare directory
* [ ] Improved model robustness
* [ ] On-device inference research
* [ ] Formal privacy/security review
* [ ] Regulatory pathway assessment

---

# 🏆 Why Sentry?

Most screening prototypes stop at:

> **Upload image → AI prediction**

Sentry goes further:

```text
                ┌──────────────────────┐
                │     User Concern     │
                └──────────┬───────────┘
                           ↓
                  📷 Image Analysis
                           +
                  📋 Risk Assessment
                           ↓
                    ⚖️ Risk Fusion
                           ↓
                 🔥 Explainable AI
                           ↓
                 🎯 Screening Level
                    ↙     ↓     ↘
                  Low   Medium   High
                    ↓      ↓      ↓
                 Monitor  Consult  Prompt
                            ↓     Evaluation
                       👨‍⚕️ Professional
                          Evaluation
```

The core philosophy is:

> **AI should not replace the clinician. AI should help the right person reach the clinician sooner.**

---

# 📊 Technology Stack

| Layer             | Technology            |
| ----------------- | --------------------- |
| Frontend          | HTML, CSS, JavaScript |
| Backend           | FastAPI               |
| Language          | Python                |
| Deep Learning     | TensorFlow / Keras    |
| CNN               | MobileNetV2           |
| Explainability    | Grad-CAM              |
| AI Assistant      | Groq LLM              |
| Report Generation | PDF generation        |
| API               | REST                  |
| Deployment        | Local / Cloud-ready   |

---

# 🔐 Environment Variables

Example:

```env
GROQ_API_KEY=your_groq_api_key
```

Never expose API keys in:

* GitHub repositories
* Frontend JavaScript
* Screenshots
* README files
* Public deployment logs

---

# 🤝 Contributing

Contributions are welcome.

A typical workflow:

```bash
git checkout -b feature/your-feature
```

Make your changes, test them locally, and then create a pull request.

Potential contribution areas:

* UI/UX improvements
* Model evaluation
* Explainability
* Accessibility
* Multilingual support
* Security
* Testing
* Documentation

---

# 👥 Team

Built with ❤️ for **[Hackathon Name]**

**Team Members**

* **[Your Name]** — AI / Backend / Full Stack
* **[Teammate Name]** — [Role]
* **[Teammate Name]** — [Role]

---

# ⚠️ Medical Disclaimer

**Sentry is an educational hackathon project and an AI-assisted oral-health screening aid.**

It is **not a medical device, diagnostic system, or substitute for professional medical advice**.

A screening result from Sentry cannot confirm or rule out oral cancer or any other disease. Any persistent, unusual, painful, bleeding, growing, or otherwise concerning oral lesion should be evaluated by an appropriately qualified healthcare professional.

Definitive diagnosis may require clinical examination and, where appropriate, further investigations such as biopsy and histopathological examination.

**Do not use Sentry to delay or avoid medical care.**

---

## ❤️ Our Mission

> **Catch it early, while it’s still simple.**

Sentry isn't trying to replace doctors.

It's trying to make the first step toward seeing one **faster, clearer, and more accessible**.

**Not a diagnosis. A first signal — always confirm with a professional.**
