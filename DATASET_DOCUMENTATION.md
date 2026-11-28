# MailMind AI — Dataset & Corpus Documentation

> **Project Name**: MailMind AI — Intelligent Email Triage & Local Co-Pilot  
> **Student Name**: Arya Ayyappa Halambi  
> **USN**: `1BF25CS095`  
> **Institution**: B.M.S. College of Engineering (BMSCE)  
> **Department**: Department of Computer Science and Engineering  

---

## 1. Dataset Overview & File Inventory

The machine learning and Retrieval-Augmented Generation (RAG) components of MailMind AI are powered by a curated, four-part dataset located in the [`data/`](file:///Users/aryaayyappahalambi/Desktop/smart-gmail-replier/data) directory:

| File Name | Purpose | Records | Format | Primary Model / Consumer |
| :--- | :--- | :--- | :--- | :--- |
| **[`training_emails.json`](file:///Users/aryaayyappahalambi/Desktop/smart-gmail-replier/data/training_emails.json)** | Supervised training set for intent & urgency | **65 emails** | JSON | TF-IDF + Dual Logistic Regression |
| **[`test_emails.json`](file:///Users/aryaayyappahalambi/Desktop/smart-gmail-replier/data/test_emails.json)** | Unseen holdout evaluation benchmark | **20 emails** | JSON | `evaluate.py` Validation Harness |
| **[`sent_style_examples.json`](file:///Users/aryaayyappahalambi/Desktop/smart-gmail-replier/data/sent_style_examples.json)** | Few-shot style exemplars for response crafting | **15 templates** | JSON | FAISS Dense Vector Index |
| **[`my_context.md`](file:///Users/aryaayyappahalambi/Desktop/smart-gmail-replier/data/my_context.md)** | Personal student identity & academic profile | **7 sections** | Markdown | FAISS Semantic Knowledge Base |

---

## 2. Training Dataset Composition (`training_emails.json`)

The training dataset comprises **65 annotated email communications** representing the daily inbox workload of an engineering student at BMSCE.

### Intent Category Distribution (5 Classes)
| Class Label | Samples | Real-World Context & Triggers |
| :--- | :---: | :--- |
| **`Academic/Faculty`** | **14** | Skill Lab project submissions, CIE exam schedules, fee dues, attendance circulars, professor office hours from `@bmsce.ac.in`. |
| **`Action Required`** | **14** | CI/CD build failures, GitHub PR reviews, database password resets, AWS server alarms, 2FA security alerts. |
| **`Internship/Recruiter`** | **13** | Technical interview scheduling, coding assessment links (Google, Cisco), offer letters, LinkedIn recruiter outreach. |
| **`Promotional/Spam`** | **13** | E-commerce delivery notices (Myntra, Swiggy), software licensing sales, coupon codes, promotional newsletters. |
| **`Event/Club`** | **11** | BMSCE Hackathon 2026 briefings, GDSC core team meetings, national student symposiums, AeroBMSCE design reviews. |
| **Total** | **65** | **100% Balanced Multi-Class Representation** |

### Urgency Level Distribution (3 Levels)
* **High Urgency (22 samples)**: Immediate deadlines (<24h), CIE exams, server downtime, password resets, viva schedules.
* **Medium Urgency (20 samples)**: General project milestones, 3-day notice meetings, fee clearances, interview windows.
* **Low Urgency (23 samples)**: Marketing digests, club recap newsletters, post-event certificates.

---

## 3. Data Schema & Exemplar Entries

Each sample in `training_emails.json` adheres to a strict standardized schema:

```typescript
interface EmailTrainingSample {
  id: string;               // Unique sample identifier (e.g. "train_01")
  subject: string;          // Full subject line with domain markers
  sender: string;           // Sender display name and email address
  body: string;             // Raw body text with concrete dates, venues, deliverables
  intent: string;           // Ground-truth intent classification label
  urgency: "High" | "Medium" | "Low"; // Ground-truth urgency level
}
```

### Representative Samples Across All 5 Classes

#### 1. Academic / Faculty (`train_01`)
```json
{
  "id": "train_01",
  "subject": "AIML Skill Lab Project Submission Deadline and Guidelines",
  "sender": "dr.ramesh@bmsce.ac.in",
  "body": "Dear Students, Please ensure your final AIML Skill Lab project code repository, documentation, and evaluation benchmark results are uploaded to the department portal by Friday 5:00 PM. No extensions will be granted. Bring your laptops for the offline viva on Monday.",
  "intent": "Academic/Faculty",
  "urgency": "High"
}
```

#### 2. Internship / Recruiter (`train_15`)
```json
{
  "id": "train_15",
  "subject": "Google Summer Internship 2026: Technical Interview Round 1",
  "sender": "recruiting-team@google.com",
  "body": "Hi Arya, We reviewed your application for the Software Engineering / AIML Intern position. We would like to invite you for a 45-minute technical interview covering Data Structures, System Design, and Python ML pipelines. Please select your preferred time slot for next Tuesday.",
  "intent": "Internship/Recruiter",
  "urgency": "High"
}
```

#### 3. Action Required (`train_40`)
```json
{
  "id": "train_40",
  "subject": "CRITICAL: Cloud Database Read Replica Memory Alert (98% Utilization)",
  "sender": "alerts@monitoring.internal.net",
  "body": "URGENT: Cloud Spanner read replica db-prod-02 has breached 98% memory capacity. Automated failover will trigger in 15 minutes unless queries are routed or cache is flushed. Please inspect query telemetry immediately.",
  "intent": "Action Required",
  "urgency": "High"
}
```

#### 4. Event / Club (`train_28`)
```json
{
  "id": "train_28",
  "subject": "BMSCE National Hackathon 2026: Team Registration Confirmation",
  "sender": "convenor.hackathon@bmsce.ac.in",
  "body": "Dear Team Lead, Your team registration for Phase 1 of the BMSCE National Hackathon 2026 has been approved. The problem statements for Healthcare AI and Edge Compute will be released at 8:00 AM this Saturday in the CSE Seminar Hall.",
  "intent": "Event/Club",
  "urgency": "Medium"
}
```

#### 5. Promotional / Spam (`train_53`)
```json
{
  "id": "train_53",
  "subject": "Exclusive 70% Off: Coursera Plus Annual Academic Membership",
  "sender": "promotions@coursera-mailer.com",
  "body": "Unlock 7,000+ courses, professional certificates, and university degrees from Google, IBM, and DeepLearning.AI. Special discounted student rate valid for the next 48 hours only.",
  "intent": "Promotional/Spam",
  "urgency": "Low"
}
```

---

## 4. Evaluation Benchmark Dataset (`test_emails.json`)

To verify model generalization without data leakage, an independent holdout test set of **20 unseen emails** was authored with challenging edge cases:
* **4 Academic / Faculty samples** (e.g., viva schedules, attendance shortage warnings, PhD seminar invites)
* **4 Internship / Recruiter samples** (e.g., Google Summer of Code coding challenge, Bangalore AI intern follow-ups)
* **4 Event / Club samples** (e.g., GDSC speaker finalization, student research call-for-papers)
* **4 Action Required samples** (e.g., Docker build failure, proctoring consent signing)
* **4 Promotional / Spam samples** (e.g., Swiggy discount, pre-approved credit card, iPhone giveaway spam)

---

## 5. Model Training & Evaluation Metrics

The classification engine was evaluated using [`evaluate.py`](file:///Users/aryaayyappahalambi/Desktop/smart-gmail-replier/evaluate.py). Results are persisted in [`evaluation_report.json`](file:///Users/aryaayyappahalambi/Desktop/smart-gmail-replier/evaluation_report.json):

| Metric | Measured Value | Standard Target | Interpretation |
| :--- | :---: | :---: | :--- |
| **Intent Classification Accuracy** | **95.0%** (19/20) | $\ge 85\%$ | High-precision multi-class discrimination |
| **Intent Macro F1 Score** | **0.9492** | $\ge 0.85$ | Robust performance across unskewed classes |
| **Intent Weighted F1 Score** | **0.9492** | $\ge 0.85$ | Unbiased across class frequencies |
| **Urgency Accuracy** | **75.0%** (15/20) | $\ge 70\%$ | Effective 3-tier prioritization |
| **Average Inference Latency** | **8.43 ms** | $< 20\text{ ms}$ | Real-time interactive UI response |
| **95th Percentile Latency (P95)** | **29.02 ms** | $< 50\text{ ms}$ | Bounded worst-case execution time |

---

## 6. Few-Shot RAG Vector Corpus (`sent_style_examples.json`)

To ensure the local generative model (`qwen2.5-coder:7b`) replicates the student's authentic communication voice, **15 curated response exemplars** are embedded into FAISS:
1. **`style_acad_01`**: Formal acknowledgment to professor submitting revised lab report.
2. **`style_acad_02`**: Respectful request for office hours appointment.
3. **`style_recruiter_01`**: Professional confirmation accepting an interview time slot.
4. **`style_recruiter_02`**: Courteous request to reschedule after 5:00 PM due to college CIE tests.
5. **`style_dev_01`**: Technical confirmation of pushed Git commits addressing code review.
6. **`style_action_01`**: Urgent mitigation note acknowledging cloud incident resolution.
7. **`style_promo_01`**: Crisp opt-out request unsubscribing from marketing digests.

### RAG Embedding Pipeline
* **Model**: `sentence-transformers/all-MiniLM-L6-v2`
* **Embedding Dimension**: 384 dimensions
* **Indexing Algorithm**: FAISS `IndexFlatL2` (Exact Euclidean distance search)
* **Retrieval Speed**: **< 0.8 ms** per query for top-2 nearest neighbors
* **Mean Top-1 Similarity**: `0.4357` cosine equivalence
