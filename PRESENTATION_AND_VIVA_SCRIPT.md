# MailMind AI — Presentation Speaking Script & Viva Defense Guide

> **Project Name**: MailMind AI — Executive Intelligent Email Client & Triage Co-Pilot  
> **Student Name**: Arya Ayyappa Halambi  
> **USN**: `1BF25CS095`  
> **Institution**: B.M.S. College of Engineering (BMSCE), Bengaluru  
> **Department**: Department of Computer Science and Engineering  
> **Evaluation Rubrics Target**: 50 / 50 Marks  

---

## 1. 30-Second Opening Elevator Pitch (Rubric: Problem Statement & Concept — 10 Marks)

> *"Good morning respected evaluators and faculty members.*  
>  
> *As engineering students and professionals, our daily inboxes are overwhelmed with diverse, high-priority correspondence—ranging from college CIE circulars and skill lab viva schedules to technical recruiter interview links, GitHub build alerts, and transactional delivery notifications.*  
>  
> *Triaging and composing thoughtful, context-aware responses to dozens of daily emails consumes hours of cognitive effort. Cloud-based LLM plugins present significant privacy hazards and lack our personal academic identity.*  
>  
> *Our project, **MailMind AI**, solves this through a **privacy-first, zero-auto-send hybrid AI architecture**. It unifies an ultra-low latency (<8.5ms) local machine learning classifier with local Small Language Model inference (**Qwen 2.5 Coder 7B**) and FAISS Retrieval-Augmented Generation (RAG). It automatically triages incoming unread emails, detects urgency and tone, synthesizes persona-matched responses, and safely saves drafts into Gmail with zero risk of unauthorized transmission."*

---

## 2. Slide-by-Slide Speaking Script (6 Slides)

### Slide 1: Problem Statement & Engineering Objectives
* **Key Visuals on Slide**: The email overload problem, security vulnerability of sending private data to 3rd-party cloud LLMs, the Zero Auto-Send constraint.
* **Exact Words to Speak**:
  > *"To address this challenge, we defined four core engineering objectives:*  
  > *1. **Local Edge Inference**: Execute all feature extraction, classification, and generative drafting locally on-device via Ollama without third-party API dependencies.*  
  > *2. **Guaranteed Zero Auto-Send**: Strictly enforce read-only and draft-creation OAuth scopes (`gmail.readonly` and `gmail.compose`), preventing the system from ever sending emails without manual user review.*  
  > *3. **Dual-Model Latency Optimization**: Realize sub-10ms instantaneous classification on initial sync while reserving multi-second generative LLM reasoning for the active user workspace.*  
  > *4. **Identity & Academic Grounding**: Maintain our institutional persona (USN: 1BF25CS095, BMSCE) across faculty emails while adopting crisp professional tones for recruiters."*

---

### Slide 2: Data Engineering & Ground-Truth Annotation (Rubric: Technical Implementation — 7 Marks)
* **Key Visuals on Slide**: Dataset distribution bar chart (65 train + 20 test), 5 intent classes, urgency breakdown.
* **Exact Words to Speak**:
  > *"A machine learning system is only as reliable as the data that grounds it. We curated and annotated a comprehensive domain-specific dataset of **85 labeled engineering emails**:*  
  > *- **65 Training Samples** balanced across five primary intent categories: Academic & Faculty, Action Required, Internship & Recruiter, Event & Club, and Promotional/Spam.*  
  > *- **20 Unseen Test Samples** serving as our holdout evaluation benchmark.*  
  > *- **15 Sent Style Exemplars** paired with a multi-chunk student context knowledge base (`my_context.md`) indexed into a dense vector space using `sentence-transformers/all-MiniLM-L6-v2`.*  
  > *Every sample is labeled for both categorical intent and tri-level urgency (High, Medium, Low)."*

---

### Slide 3: 3-Tier System Architecture (Rubric: Design & Flow — 6 Marks)
* **Key Visuals on Slide**: The 3-Tier Architectural Diagram (Ingestion Layer $\rightarrow$ ML Classifier & RAG Layer $\rightarrow$ Generative SLM Layer $\rightarrow$ User Workspace).
* **Exact Words to Speak**:
  > *"Our system operates across three seamlessly integrated layers:*  
  > *1. **The Ingestion & Safety Layer**: Connects to the official Google Gmail v1 REST API using OAuth 2.0 with cryptographic PKCE flow. It synchronizes unread threads and extracts sanitized plain-text and rich HTML payloads.*  
  > *2. **The Fast Classifier & RAG Layer**: A TF-IDF vectorizer extracts unigram and bigram features across 3,500 dimensions. Dual calibrated Logistic Regression models predict the intent and urgency in just **8.43 milliseconds**. Simultaneously, FAISS retrieves the top-2 most stylistically similar past emails.*  
  > *3. **The Local Foundation Model Layer**: Using the `qwen2.5-coder:7b` parameter model running over local Ollama, the system performs structured JSON reasoning, outputting plain-English summaries, expected deliverables, and three distinct drafting perspectives."*

---

### Slide 4: Triple-Draft Co-Pilot & Anti-Role-Inversion Guardrails (Rubric: Code/Model Parameters — 8 Marks)
* **Key Visuals on Slide**: The 3 Draft Perspectives (Suggested, Desired, Hybrid) and the Guardrail Pipeline.
* **Exact Words to Speak**:
  > *"In production email systems, one draft is never enough. MailMind AI generates three synchronized drafts simultaneously:*  
  > *- **Suggested (AI Autonomous)**: Follows the algorithmic strategy (e.g. Acknowledge & Archive, Request 10-Min Sync, Confirm Attendance).*  
  > *- **Desired (Your Prompt)**: A Grammarly-grade transformation of whatever steering prompt the user types.*  
  > *- **Hybrid (Merged Context)**: Intelligently synthesizes specific reference details (tracking numbers, lab dates) with the user's custom instructions.*  
  >  
  > *Critically, small language models often suffer from **Role Inversion** on transactional emails—falsely speaking as the seller (saying 'Thank you for your patience, we have shipped your order'). We designed a deterministic validation guardrail that rejects hallucinated seller phrases and guarantees the student is always speaking as the recipient."*

---

### Slide 5: Live System Demonstration (Rubric: Clarity & Organization — 5 Marks)
* **Action**: Switch to Safari showing `http://localhost:8000`.
* **Step-by-Step Demo Flow**:
  1. **Show Live Gmail Connection**: Point out `aryaayyappahalambi@gmail.com` active sync with 10,000+ messages.
  2. **Select an Academic Faculty Email**: Highlight how the UI identifies the professor, automatically formats the formal salutation (*Dear Dr. Ramesh,*), attaches the institutional signature with USN `1BF25CS095`, and extracts the CIE exam deadline.
  3. **Select an Order / Security Email**: Show that the system automatically parses the tracking ID (e.g., `MYSP1514215513`).
  4. **Demo Personalized Prompt Studio**: Type *"I want to enquire about the delivery date"* $\rightarrow$ click **Send Prompt** $\rightarrow$ show that the **Hybrid** tab generates a polite inquiry citing the exact tracking ID.
  5. **Demo Zero Auto-Send**: Click **Save to Gmail Drafts** $\rightarrow$ show confirmation toast $\rightarrow$ verify that the draft appears in your real Gmail drafts folder.

---

### Slide 6: Results & Evaluation Metrics (Rubric: Q&A Session — 8 Marks)
* **Key Visuals on Slide**: Evaluation metrics table, confusion matrix summary, latency comparisons.
* **Exact Words to Speak**:
  > *"We verified the pipeline against our holdout benchmark of 20 unseen test emails using `evaluate.py`:*  
  > *- **Intent Classification Accuracy**: **95.0%** (Macro F1: **0.9492**, Weighted F1: **0.9492**)*  
  > *- **Urgency Prediction Accuracy**: **75.0%***  
  > *- **Average Classification Latency**: **8.43 ms** (P95: 29.02 ms)*  
  > *- **Compute Footprint**: 100% on-device on Apple Silicon; zero cloud subscription costs and zero API rate limits.*  
  >  
  > *This concludes our presentation. We would now be delighted to take any questions from the panel."*

---

## 3. Top 10 Tough Viva Questions & High-Scoring Answers

### Q1: Why use TF-IDF + Logistic Regression when you already have Qwen 2.5 Coder?
> **Answer**: *"Real-time inbox sync requires processing dozens of unread emails simultaneously. TF-IDF with calibrated Logistic Regression executes in **8.43 milliseconds per email** with virtually zero CPU or memory footprint, achieving 95.0% accuracy. If we ran Qwen 2.5 on all 25 emails at once, inference would take over 45 seconds. By using Logistic Regression as our Tier-1 filter and reserving Qwen 2.5 for the single active email in Tier-2, we achieve the best of both worlds: instant UI loading and deep contextual drafting."*

### Q2: How does the Zero Auto-Send Guarantee work programmatically?
> **Answer**: *"It is enforced at the OAuth credential level. When authenticating with Google, our application requests only two least-privilege scopes: `https://www.googleapis.com/auth/gmail.readonly` and `https://www.googleapis.com/auth/gmail.compose`. We deliberately omit `https://www.googleapis.com/auth/gmail.send`. Under Google's API permission model, it is physically impossible for the client to transmit an email. All outputs are staged into the user's Gmail Drafts folder using `service.users().drafts().create()`."*

### Q3: What is FAISS and what role does it play in this project?
> **Answer**: *"FAISS (Facebook AI Similarity Search) is an optimized library for dense vector similarity search. We use `all-MiniLM-L6-v2` to convert our 15 sent email templates and personal background markdown chunks into 384-dimensional dense vectors. When an incoming email arrives, FAISS performs an exact Euclidean distance ($L_2$) search in under 1ms, returning the two most relevant past response examples. These are injected into Qwen 2.5's prompt as few-shot context to replicate my authentic writing style."*

### Q4: How did you solve the 'Role Inversion' problem with Qwen 2.5?
> **Answer**: *"General language models trained on web and customer support corpora frequently confuse the recipient's role in transactional emails—for instance, replying to an order shipment notification by thanking the customer for their patience. We resolved this through a two-stage approach:  
> 1. Strict prompt persona framing: instructing the model that Arya is strictly the recipient/customer writing to the company.  
> 2. The `_is_invalid_draft()` validation gate: a post-generation checker that scans for seller markers ('your order has been shipped', 'thank you for shopping with us'). If detected, it immediately falls back to our deterministic context-anchored heuristic engine."*

### Q5: How is the academic signature managed between professors and recruiters?
> **Answer**: *"The system checks the classified intent and sender domain. If the email is from `bmsce.ac.in` or classified as `Academic/Faculty`, it automatically applies formal salutations ('Dear Dr./Prof.') and appends the academic sign-off with USN `1BF25CS095` and department details. For recruiters, GitHub developers, or companies, it strictly suppresses USN and college metadata, signing off cleanly as 'Best regards, Arya Ayyappa Halambi'."*

### Q6: What happens if Ollama or the local 7B model is not running during evaluation?
> **Answer**: *"The system includes an automatic fail-safe called `_generate_triple_heuristic_drafts`. If Ollama is offline or times out after 35 seconds, the engine generates context-anchored heuristic drafts in under 1 millisecond. It extracts dates, venues, deadlines, and tracking IDs using regular expressions and populates all three draft perspectives seamlessly."*

### Q7: What are the primary features used by the Logistic Regression classifier?
> **Answer**: *"We use a TF-IDF vectorizer configured with `ngram_range=(1, 2)` (both single words and word pairs), sublinear term frequency scaling (`sublinear_tf=True`), English stop-word removal, and a ceiling of 3,500 maximum features. Features are generated from a combined text string of `Subject + Sender + Body`."*

### Q8: What was your model accuracy on the unseen test dataset?
> **Answer**: *"Our benchmark evaluation on 20 unseen test emails achieved an overall intent accuracy of **95.0%** (19 out of 20 correct), with a macro-averaged F1 score of **0.9492** and weighted F1 of **0.9492**. Only one borderline email between Event/Club and Recruiter was misclassified."*

### Q9: Why did you choose Qwen 2.5 Coder 7B over models like Llama 3 or Mistral?
> **Answer**: *"Qwen 2.5 Coder 7B demonstrates superior instruction-following for structured JSON outputs, has exceptional comprehension of technical Git, PR, and programming emails, and runs comfortably on 8GB to 16GB Apple Silicon unified memory using 4-bit quantization with an average token generation speed exceeding 35 tokens per second."*

### Q10: How does the Personalized Prompt Studio differ from standard LLM prompting?
> **Answer**: *"Standard LLM prompting echoes raw user instructions or outputs informal chat text. In MailMind AI, the prompt studio runs our **Grammarly Intent Co-Pilot**. If the user types a raw fragment like 'ask for delivery date' or 'tell them I am busy with exams', it automatically converts the fragment into second-person professional email prose, binds it with reference entities (like Tracking IDs), and outputs a ready-to-save draft."*
