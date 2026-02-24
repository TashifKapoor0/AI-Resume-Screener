🚀 AI Resume Screener & Job Match Engine

An intelligent AI-powered Resume Screening & Candidate Matching System that evaluates resumes beyond keyword matching — understanding context, experience depth, and career growth.

Built to simulate real-world recruiter evaluation using LLMs + NLP + Semantic Similarity.

📌 Problem Statement
Recruiters receive hundreds of resumes for a single job.
Traditional ATS systems:
❌ Perform only keyword matching
❌ Miss context and semantic meaning
❌ Fail to rank candidates intelligently
❌ Cannot explain why a candidate is shortlisted
This project solves that problem using AI.

🎯 Key Features
✅ AI Resume Analysis
Extracts resume content from PDF/DOCX
Cleans and preprocesses text
Removes signatures and irrelevant sections

✅ Semantic Job Matching
Uses SentenceTransformers for embedding generation
Calculates similarity between resume and job description
Context-aware ranking (not just keyword match)

✅ LLM-Based Evaluation (Google Gemini)
Skill gap analysis
Strength identification
Experience validation
Shortlisting recommendation
AI-generated recruiter summary

✅ Candidate Ranking Dashboard
Similarity scoring
Rank ordering
Visual charts using Plotly

✅ Excel Export
Download ranked candidates as .xlsx
Structured HR-ready output

🛠️ Tech Stack
Frontend: Streamlit
LLM: Google Gemini API
Embeddings: SentenceTransformers
ML Utilities: scikit-learn
Visualization: Plotly
Document Parsing: pdfplumber, python-docx
Data Handling: Pandas
Excel Export: openpyxl

🏗️ Project Architecture
Resume Upload → Text Extraction → Cleaning
                ↓
        Embedding Generation
                ↓
    Job Description Embedding
                ↓
        Cosine Similarity Score
                ↓
        LLM Evaluation (Gemini)
                ↓
        Ranking + Explanation
                ↓
        Dashboard + Excel Export

📂 Project Structure
AI-Resume-Screener/
│
├── app.py
├── requirements.txt
├── .env
├── README.md
└── .gitignore

⚙️ Installation
1️⃣ Clone the repository
git clone https://github.com/yourusername/AI-Resume-Screener.git
cd AI-Resume-Screener

2️⃣ Create virtual environment
python -m venv venv
venv\Scripts\activate   # Windows

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Add your Gemini API Key
Create a .env file:
GEMINI_API_KEY=your_api_key_here

▶️ Run the Application
streamlit run app.py

📊 How It Works
Upload resumes (PDF/DOCX)
Paste Job Description
AI analyzes resumes
System calculates similarity score
Gemini evaluates:
Skill match
Experience relevance
Gaps
Shortlisting decision
Candidates ranked automatically
Export results to Excel

📈 Example Use Cases
HR departments
Recruitment agencies
Campus hiring
Bulk candidate screening
Technical hiring automation

🔐 Security Notes
.env is excluded via .gitignore
API keys are never stored in code
Uploaded resumes are processed temporarily

🚀 Future Improvements
Multi-job comparison
Resume skill extraction module
Bias detection layer
Candidate clustering
Cloud deployment
Authentication system

👨‍💻 Author
Tashif Kapoor
AI Engineer | LLM Systems | Applied NLP
