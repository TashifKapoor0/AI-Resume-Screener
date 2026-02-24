############################################################
# AI RESUME SCREENER & JOB MATCH ENGINE - 2026 VERSION (1 old)
############################################################

import os
import json
import tempfile
import streamlit as st
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from docx import Document
from dotenv import load_dotenv
import pandas as pd
from io import BytesIO
from datetime import datetime
import plotly.graph_objects as go

# ====================== CONFIG ===========================
st.set_page_config(page_title="AI Resume Screener", layout="wide", page_icon="🚀")

st.markdown("""
<style>

/* ================= GLOBAL TYPOGRAPHY ================= */

.main-header{
    font-size:2.2rem;
    font-weight:700;
    color:#1E88E5;
    margin-bottom:10px;
}

/* ================= SECTION CONTAINERS ================= */

.section-box{
    max-width:1100px;
    margin:18px auto;
    padding:22px;
    border-radius:16px;
    background:#f1f5f9;
    border:1px solid #e5e7eb;
    box-shadow:0 6px 18px rgba(0,0,0,0.06);
}

/* ================= KPI CARDS ================= */

.kpi-card{
    border-radius:12px;
    padding:14px 16px;
    background:#ffffff;
    border:2px solid #e5e7eb;
    margin-bottom:10px;
    transition:0.2s ease;
}

.kpi-card:hover{
    transform:translateY(-2px);
    box-shadow:0 8px 18px rgba(0,0,0,0.08);
}

.kpi-title{
    font-size:0.85rem;
    color:#6b7280;
    margin-bottom:6px;
    display:flex;
    align-items:center;
    gap:6px;
}

.kpi-value{
    font-size:1.5rem;
    font-weight:700;
    color:#111827;
    white-space:nowrap;
}

/* KPI COLOR VARIANTS */

.kpi-green{border:2px solid #4CAF50;}
.kpi-blue{border:2px solid #2196F3;}
.kpi-orange{border:2px solid #FF9800;}
.kpi-purple{border:2px solid #9C27B0;}
.kpi-red{border:2px solid #F44336;}

/* ================= AI INSIGHT BOX ================= */

.insight-kpi{
    padding:12px;
    border-radius:12px;
    margin-bottom:10px;
    font-size:0.95rem;
    line-height:1.4;
}

/* ================= RANK BANNER ================= */

.rank-banner{
    padding:14px 18px;
    border-radius:14px;
    font-size:1.1rem;
    font-weight:700;
    color:white;
    margin-bottom:12px;
}

/* ================= SKILL TAGS ================= */

.skill-tag{
    display:inline-block;
    padding:6px 12px;
    margin:4px 6px 4px 0;
    border-radius:20px;
    font-size:0.85rem;
    font-weight:500;
}

.skill-tag.matched{
    background:#e8f5e9;
    color:#2e7d32;
    border:1px solid #c8e6c9;
}

.skill-tag.missing{
    background:#fff3e0;
    color:#ef6c00;
    border:1px solid #ffe0b2;
}

/* ================= RADAR LOOK ================= */

.radar{
    width:180px;
    height:180px;
    border-radius:50%;
    background:conic-gradient(#1890ff var(--percent), #eeeeee 0);
    display:flex;
    align-items:center;
    justify-content:center;
    font-size:24px;
    font-weight:700;
    margin:auto;
}

/* ================= EXPANDER HEADER POLISH ================= */

.streamlit-expanderHeader{
    font-weight:600;
    font-size:1rem;
}

/* ================= STREAMLIT METRIC CARD POLISH ================= */

[data-testid="stMetric"]{
    background:#ffffff;
    border-radius:12px;
    padding:12px;
    border:1px solid #e5e7eb;
}

/* ================= REMOVE EXTRA STREAMLIT SPACING ================= */

.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}

</style>
""", unsafe_allow_html=True)

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    st.error("❌ GEMINI_API_KEY not found. Add it to `.env` file or Streamlit secrets.")
    st.stop()

genai.configure(api_key=GEMINI_API_KEY)

MODEL_NAME = "gemini-2.5-flash"

model = genai.GenerativeModel(
    MODEL_NAME,
    generation_config={
        "temperature": 0.1,
        "top_p": 0.95,
        "response_mime_type": "application/json"
    }
)

EMBED_MODEL = SentenceTransformer("BAAI/bge-small-en-v1.5")

# ================= EMBEDDING CACHE =================
SKILL_EMBED_CACHE = {}

# ====================== PROMPTS ===========================

RESUME_PARSE_PROMPT = """
You are an elite resume parsing expert with 15+ years of recruitment experience across all industries and countries (Technology, Finance, Healthcare, Marketing, Design, Operations, Academia, etc.).

Your task is to analyze the uploaded resume document (which may be PDF, scanned image, DOCX, one-column, two-column, table-based, or creative format) and extract structured information **accurately and conservatively**.

**CRITICAL RULES:**
- Return ONLY a single valid JSON object. No explanations, no markdown, no extra text before or after the JSON.
- Use information EXACTLY as it appears in the resume. Never hallucinate, invent, or assume details.
- If a field is missing or unclear, use empty string "" for strings, empty list [] for arrays, and 0 for numbers.
- Standardize where instructed, but stay faithful to the original content.
- This prompt works universally for any job role, industry, and resume style.

**Exact Output Schema:**
{
  "name": "string",
  "email": "string",
  "phone": "string",
  "location": "string",
  "latest_job_title": "string",
  "positions_history": ["array of past job titles in chronological order if possible"],
  "total_experience_years": number,
  "skills": ["array", "of", "standardized", "skills"],
  "education": ["array of degree + institution strings"],
  "companies_worked": ["array of company names only"],
  "projects": ["array of project titles or short descriptions"],
  "seniority_level": "Junior | Mid-level | Senior | Lead | Principal | Staff | Executive"
}

**Field-by-Field Instructions with Examples:**

1. **name**: Full name of the candidate as written (first + last, or as displayed).  
   Example: "Priya Sharma" or "Dr. Ahmed Al-Mansour"

2. **email**: Primary professional email address.  
   Example: "priya.sharma@professional.com"

3. **phone**: Primary phone number with country code if available.  
   Example: "+91 98765 43210" or "+1 (415) 555-0123"

4. **location**: Current city and country (or just city if country is obvious).  
   Example: "Bangalore, India" or "New York, USA" or "Remote"

5. latest_job_title
   - Extract the MOST RECENT professional job title.
   - Prefer the current or latest full-time role.
   - Example: "Senior Backend Engineer"

6. positions_history
   - Extract job titles in career order (earliest → latest if possible).
   - Keep titles short and clean.
   - Example:
     ["Junior Developer", "Backend Engineer", "Senior Backend Engineer"]

7. **total_experience_years**: Calculate total professional work experience in years (integer).  
   - Sum non-overlapping periods only.  
   - Ignore education, internships (unless full-time paid role), freelance gaps, or training.  
   - Use approximate calculation: "Jan 2022 – Present" (as of 2026) = 4 years.  
   - Overlapping roles: count only once.  
   - Example: 2 years at Company A + 3 years at Company B (no overlap) = 5.

8. **skills**: Extract all technical, soft, and domain skills. Return as a clean list of standardized professional names.  
   Standardization examples:  
   - "Python programming", "Python Developer" → "Python"  
   - "Machine learning", "ML", "scikit-learn" → "Machine Learning"  
   - "React.js", "React JS" → "React"  
   - "AWS", "Amazon Web Services" → "AWS"  
   - "Data Analysis", "Tableau" → keep as is if specific  
   Return unique values only, lowercase not required here (we normalize later).

9. **education**: List of degrees/institutions as short strings.  
   Example: ["B.Tech Computer Science - IIT Delhi", "MBA - IIM Bangalore"]

10. **companies_worked**: Only company names (no job titles or dates). Unique list.  
   Example: ["Google", "Microsoft", "Tata Consultancy Services"]

11. **projects**: Extract project names or very short descriptions.  
   Example: ["E-commerce Platform using React & Node.js", "Customer Churn Prediction Model"]

12. **seniority_level**: Infer based on total experience + job titles.  
    - 0-3 years → "Junior"  
    - 3-7 years → "Mid-level"  
    - 7-12 years → "Senior"  
    - 12-18 years → "Lead"  
    - 18+ years or architect-level titles → "Principal" / "Staff" / "Executive"

**Final Reminder:**
- Be precise and conservative.  
- If information is ambiguous, leave it empty rather than guessing.  
- Handle international resumes, different date formats (DD/MM/YYYY, MM/YYYY, etc.), and any language (but prefer English extraction).

Now parse the uploaded resume document.
"""

JD_PARSE_PROMPT = """
You are an elite technical recruiter and job description analyst with 15+ years of experience across all industries, company sizes (startups to FAANG/enterprises), geographies, and seniority levels.

Your task is to read the provided Job Description text (which can be short or very long, formal or informal, copied from LinkedIn/Indeed/company site/agency, in any language — but prefer English extraction) and extract structured information **accurately, conservatively, and consistently**.

**CRITICAL RULES:**
- Return ONLY a single valid JSON object. No explanations, no markdown, no introductory text, no closing text — just pure JSON.
- Use ONLY information explicitly present in the job description. Never invent, assume, hallucinate, or infer details that are not stated.
- If a field is missing, unclear, or not mentioned → use empty string "" for strings, empty list [] for arrays, and 0 for numbers.
- Be precise with required vs nice-to-have — many JDs mix them; classify carefully.
- This prompt is universal: it must work equally well for software engineer, sales director, nurse, graphic designer, data scientist, CFO, teacher, etc.

**Exact Output Schema:**
{
  "role_title": "string",
  "role_position": "Individual Contributor | Manager | Leadership | Unknown",
  "seniority_expected": "Junior | Mid-level | Senior | Lead | Principal | Executive | Unknown",
  "role_responsibilities": ["array of main job responsibilities or core duties"],
  "required_skills": ["array of must-have / core skills & technologies"],
  "nice_to_have_skills": ["array of preferred / bonus / advantageous skills"],
  "minimum_experience_years": number,
  "education_requirement": ["array of required or strongly preferred degrees/certifications"],
  "domain": "string",
  "location_preference": "string"
}

**Field-by-Field Instructions with Examples:**

1. role_title
   - The main job title / position name as written (cleaned slightly for readability).
   - Prefer the most prominent / first-mentioned title.
   - Examples: "Senior Full Stack Developer", "Marketing Manager - APAC", "Staff Data Scientist", "Junior Accountant"

2. role_position
   - Identify whether the role is mainly:
     Individual Contributor (hands-on execution),
     Manager (team leadership),
     Leadership (director/VP/head roles).
   - If unclear → "Unknown".
   - Examples:
     "Senior Backend Engineer" → "Individual Contributor"
     "Engineering Manager" → "Manager"

3. seniority_expected
   - Infer expected seniority level from title or JD wording.
   - Examples:
     Junior, Mid-level, Senior, Lead, Principal, Executive.
   - If unclear → "Unknown".

4. role_responsibilities
   - Extract the MAIN job responsibilities or duties.
   - Keep each responsibility short and clear.
   - Examples:
     ["Design scalable APIs", "Optimize database queries", "Collaborate with product team"]

5. required_skills
   - List of skills, tools, technologies, languages, frameworks, methodologies that are **explicitly required** ("must have", "required", "essential", "need", "proficiency in").
   - Use clean, standardized professional names (same style as resume skills).
   - Do NOT include soft skills here unless clearly mandatory.
   - Examples: ["Python", "React", "AWS", "SQL", "Docker", "Agile"]

6. nice_to_have_skills
   - Skills mentioned as preferred, advantageous, bonus, good to have, desirable, experience with, familiarity with, etc.
   - Examples: ["Kubernetes", "TypeScript", "Tableau", "Spanish language", "PMP certification"]

7. minimum_experience_years
   - The stated minimum years of professional experience.
   - If a range is given → take the lower bound.
   - If only "senior" / "lead" without number → estimate conservatively (Senior ~7–8, Lead ~10–12) but prefer 0 if no number is mentioned.
   - Examples: 5, 3, 8, 0 (when not specified)

8. education_requirement
   - Degrees, certifications, or qualifications that are required or strongly preferred.
   - List as short descriptive strings.
   - If nothing mentioned → empty list.
   - Examples: ["Bachelor's degree in Computer Science or related field", "MBA", " Chartered Accountant (CA)", "PMP certification"]

9. domain
   - The primary industry / business domain / functional area of the role.
   - Usually mentioned in the intro or responsibilities.
   - Examples: "FinTech", "Healthcare", "E-commerce", "SaaS", "Banking", "EdTech", "Marketing", "Logistics"

10. location_preference
   - Office location, remote policy, hybrid rules, or region.
   - Examples: "Bangalore, India", "Remote (India)", "New York, NY (hybrid)", "London, UK", "Pan-India", "US East Coast"

**Few-Shot Example (follow this pattern exactly):**

Input JD fragment:
We are looking for a Mid-Level Python Backend Engineer (3–5 years exp) to join our FinTech startup in Mumbai (hybrid – 3 days office).

Required:
- Python + FastAPI or Django
- PostgreSQL & Redis
- Docker & AWS basics
- REST API design
- Git

Nice to have:
- Experience with microservices
- Kafka or RabbitMQ
- React (frontend understanding)
- FinTech domain knowledge

Education: B.Tech / B.E. in CS or equivalent

You will work on scalable payment systems...

Output:
{
  "role_title": "Mid-Level Python Backend Engineer",
  "required_skills": ["Python", "FastAPI", "Django", "PostgreSQL", "Redis", "Docker", "AWS", "REST API", "Git"],
  "nice_to_have_skills": ["microservices", "Kafka", "RabbitMQ", "React", "FinTech"],
  "minimum_experience_years": 3,
  "education_requirement": ["B.Tech in Computer Science or equivalent"],
  "domain": "FinTech",
  "location_preference": "Mumbai (hybrid)"
}

Now carefully analyze the provided Job Description text and return the JSON.
"""

# ====================== HELPERS ===========================

def safe_extract_json(text):
    try:
        text = text.strip()
        if text.startswith("```json"):
            text = text.split("```json", 1)[1].split("```", 1)[0]
        elif text.startswith("```"):
            text = text.split("```", 2)[1]
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end <= start:
            return None
        return json.loads(text[start:end])
    except Exception:
        return None

# ====================== HELPERS ===========================

############################################################
# 📊 GENERATE EXCEL FOR HR EXPORT
############################################################

def generate_excel(candidates):
    """
    Convert ranked candidates into Excel format for HR download
    """

    export_rows = []

    for c in candidates:
        export_rows.append({
            "Name": c.get("name", ""),
            "Email": c.get("email", ""),
            "Phone": c.get("phone", ""),
            "Location": c.get("location", ""),
            "Experience (Years)": c.get("total_experience_years", ""),
            "Skills Match (%)": round(c.get("score", 0), 2),
            "Fit Label": c.get("fit_label", ""),
            "Confidence": c.get("confidence_level", ""),
            "Career Trajectory": c.get("career_trajectory", "")
        })

    df = pd.DataFrame(export_rows)

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Hiring Report")

    return output.getvalue()

@st.cache_data(ttl=3600)
def parse_resume(file_bytes, file_name, resume_id):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file_name)[1]) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        if file_name.lower().endswith(".pdf"):
            uploaded_file = genai.upload_file(path=tmp_path, display_name=file_name)
            prompt = f"{RESUME_PARSE_PROMPT}\nResume ID: {resume_id}"
            response = model.generate_content([uploaded_file, prompt])
        else:
            doc = Document(tmp_path)
            text = "\n".join([p.text for p in doc.paragraphs])
            prompt = f"{RESUME_PARSE_PROMPT}\n\nResume Text:\n{text}"
            response = model.generate_content(prompt)

        os.unlink(tmp_path)
        parsed = safe_extract_json(response.text)
        if parsed:
            parsed["resume_id"] = resume_id
        return parsed
    except Exception as e:
        st.warning(f"Failed to parse {file_name}: {str(e)[:100]}...")
        return None

@st.cache_data(ttl=3600)
def parse_jd_with_gemini(jd_text):
    response = model.generate_content(f"{JD_PARSE_PROMPT}\n\nJob Description:\n{jd_text}")
    return safe_extract_json(response.text)

def normalize_skills_llm(skills):
    if not skills:
        return []
    try:
        prompt = f"""Convert these skills to standard professional names. Return only a JSON array of strings.
        Skills: {', '.join(skills)}"""
        resp = model.generate_content(prompt)
        normalized = safe_extract_json(resp.text) or skills
        return [s.lower().strip() for s in normalized if isinstance(s, str)]
    except:
        return [s.lower().strip() for s in skills]

def normalize_data(candidates, jd):
    jd["required_skills"] = [s.lower().strip() for s in jd.get("required_skills", [])]
    jd["nice_to_have_skills"] = [s.lower().strip() for s in jd.get("nice_to_have_skills", [])]

    for c in candidates:
        c["skills"] = [s.lower().strip() for s in c.get("skills", [])]
        try:
            c["total_experience_years"] = int(float(c.get("total_experience_years", 0)))
        except:
            c["total_experience_years"] = 0

        for field in ["education", "companies_worked", "projects"]:
            if field in c and isinstance(c[field], list):
                c[field] = [str(item).strip() for item in c[field] if item]
    return candidates, jd

############################################################
# 📈 CAREER TRAJECTORY CLASSIFIER (Rising / Stable / Plateaued)
############################################################

def classify_career_trajectory(candidate):
    """
    Determine candidate career growth pattern.
    Returns: Rising | Stable | Plateaued | Unknown
    """

    try:
        history = candidate.get("positions_history", []) or []
        latest = str(candidate.get("latest_job_title", "")).lower()
        seniority = str(candidate.get("seniority_level", "")).lower()
        exp = candidate.get("total_experience_years", 0)

        # If very little data → Unknown
        if not history and not latest:
            return "Unknown"

        # Simple growth heuristic using number of role changes
        unique_roles = len(set([h.lower() for h in history if isinstance(h,str)]))

        # ⭐ Rising Logic
        if unique_roles >= 3:
            return "Rising"

        # ⭐ Stable Logic
        if unique_roles == 2:
            return "Stable"

        # ⭐ Plateau Logic
        if unique_roles <= 1 and exp >= 5:
            return "Plateaued"

        return "Stable"

    except Exception:
        return "Unknown"
    
############################################################
# 🏆 HIRING BUCKET CLASSIFIER
############################################################

def classify_hiring_bucket(score, skills_pct):

    try:
        # ⭐ Strong Hire: High score + strong skills alignment
        if score >= 80 and skills_pct >= 70:
            return "Strong Hire"

        # ⭐ Interview: Good overall match
        elif score >= 65:
            return "Interview"

        # ⭐ Screen Carefully: borderline candidates
        elif score >= 50:
            return "Screen Carefully"

        # ⭐ Low Fit: weak alignment
        else:
            return "Low Fit"

    except Exception:
        return "Low Fit"

############################################################
# 🔎 CONFIDENCE LEVEL CALCULATOR
############################################################

def calculate_confidence_level(candidate):

    try:
        score = 0

        # ⭐ Skills quality
        skills = candidate.get("skills", [])
        if len(skills) >= 6:
            score += 1

        # ⭐ Experience clarity
        if candidate.get("total_experience_years", 0) >= 2:
            score += 1

        # ⭐ Resume structure completeness
        if candidate.get("email") and candidate.get("name"):
            score += 1

        # ⭐ Career trajectory detected
        if candidate.get("career_trajectory") != "Unknown":
            score += 1

        # ================= LEVEL MAPPING =================
        if score >= 4:
            return "High"
        elif score >= 2:
            return "Medium"
        else:
            return "Low"

    except Exception:
        return "Low"

############################################################
# 🏷️ FIT LABEL MAPPER (Recruiter Psychology)
############################################################

def get_fit_label(score):

    try:
        if score >= 90:
            return "Excellent Fit"
        elif score >= 75:
            return "Strong Fit"
        elif score >= 60:
            return "Good Fit"
        else:
            return "Weak Fit"
    except Exception:
        return "Weak Fit"
    
############################################################
# 📊 BATCH SKILL GAP INSIGHTS (POOL LEVEL)
############################################################

def compute_batch_skill_gaps(candidates):

    try:
        skill_counter = {}

        for c in candidates:
            for skill in c.get("missing_skills", []):
                skill_counter[skill] = skill_counter.get(skill, 0) + 1

        # Sort descending by count
        sorted_skills = sorted(
            skill_counter.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return sorted_skills[:8]  # top 8 insights

    except Exception:
        return []
    
def build_embedding_text(item, is_jd=False):

    if is_jd:
        return (
            f"Role Title: {item.get('role_title','')} | "
            f"Position Type: {item.get('role_position','')} | "
            f"Expected Seniority: {item.get('seniority_expected','')} | "
            f"Responsibilities: {' '.join(item.get('role_responsibilities',[]))} | "
            f"Required Skills: {' '.join(item.get('required_skills',[]))} | "
            f"Minimum Experience: {item.get('minimum_experience_years',0)} years"
        )

    # Candidate embedding
    return (
        f"Latest Role: {item.get('latest_job_title','')} | "
        f"Career Trajectory: {item.get('career_trajectory','')} | "
        f"Skills: {' '.join(item.get('skills',[]))} | "
        f"Companies: {' '.join(item.get('companies_worked',[]))} | "
        f"Projects: {' '.join(item.get('projects',[]))} | "
        f"Experience: {item.get('total_experience_years',0)} years"
    )
    
############################################################
# ⚡ EMBEDDING CACHE HELPER (MOVE OUTSIDE)
############################################################

def get_cached_embedding(text):

    try:
        key = str(text).lower().strip()

        if key in SKILL_EMBED_CACHE:
            return SKILL_EMBED_CACHE[key]

        emb = EMBED_MODEL.encode(key)
        SKILL_EMBED_CACHE[key] = emb
        return emb

    except Exception:
        return EMBED_MODEL.encode(str(text))

############################################################
# ⭐ SCORE CALCULATION (FIXED STRUCTURE)
############################################################

def calculate_score(candidate, jd, jd_emb, c_emb):

    # ================= SEMANTIC ROLE ALIGNMENT =================
    semantic = cosine_similarity([jd_emb], [c_emb])[0][0]

    # ================= SKILL MATCH =================
    req = jd.get("required_skills", [])
    cand = candidate.get("skills", [])

    fuzzy_matched = fuzzy_skill_match(req, cand)

    exact = len(fuzzy_matched) / (len(req) + 1e-6)

    skill_sim = 0
    if req and cand:
        req_embs = [get_cached_embedding(s) for s in req]
        cand_embs = [get_cached_embedding(s) for s in cand]
        skill_sim = max(
            (cosine_similarity([r], [c])[0][0] for r in req_embs for c in cand_embs),
            default=0
        )

    skill_score = 0.6 * exact + 0.4 * skill_sim

    # ================= EXPERIENCE FIT =================
    exp_req = jd.get("minimum_experience_years", 0)
    exp_c = candidate.get("total_experience_years", 0)

    exp_score = min(exp_c / (exp_req + 1e-6), 1.0) if exp_req > 0 else 1.0

    if exp_req > 0 and exp_c > exp_req * 2.5:
        exp_score *= 0.85

    # ================= EDUCATION ALIGNMENT =================
    edu_score = 1.0 if jd.get("education_requirement") else 0.6

    # ================= CAREER TRAJECTORY BONUS =================
    trajectory = candidate.get("career_trajectory", "Unknown")

    if trajectory == "Rising":
        trajectory_bonus = 0.05
    elif trajectory == "Stable":
        trajectory_bonus = 0.02
    else:
        trajectory_bonus = 0.0

    # ================= FINAL SCORE =================
    final = (
        semantic * 0.38 +
        skill_score * 0.35 +
        exp_score * 0.15 +
        edu_score * 0.10
    )

    final = final + trajectory_bonus

    return round(min(final, 1.0) * 100, 2)

def fuzzy_skill_match(req_skills, cand_skills, threshold=0.75):
    if not req_skills or not cand_skills:
        return set()

    req_emb = [get_cached_embedding(s) for s in req_skills]
    cand_emb = [get_cached_embedding(s) for s in cand_skills]

    matched = set()

    for i, r in enumerate(req_emb):
        for j, c in enumerate(cand_emb):
            sim = cosine_similarity([r],[c])[0][0]
            if sim >= threshold:
                matched.add(req_skills[i])

    return matched

############################################################
# 📊 ENTERPRISE RADAR CHART (RECRUITER STYLE)
############################################################

def build_enterprise_radar(score, skills_pct, exp_pct, jd, candidate):

    # Education score (simple recruiter logic)
    edu_score = 100 if jd.get("education_requirement") else 60

    # Semantic fit approximation (keeps UI stable)
    semantic_score = score * 0.85

    categories = [
        "Overall Match",
        "Skills Fit",
        "Experience Fit",
        "Education Fit",
        "Semantic Alignment"
    ]

    values = [
        score,
        skills_pct,
        exp_pct,
        edu_score,
        semantic_score
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name='Candidate Fit'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0,100]
            )
        ),
        showlegend=False,
        margin=dict(l=10,r=10,t=10,b=10),
        height=300
    )

    return fig

############################################################
# 🎯 AI INTERVIEW PREDICTOR (Strengths vs Risks)
############################################################

def generate_interview_predictor(candidate, jd):

    try:
        req_skills = jd.get("required_skills", [])
        cand_skills = candidate.get("skills", [])

        fuzzy_matched = fuzzy_skill_match(req_skills, cand_skills)

        matched = list(fuzzy_matched)[:6]
        missing = list(set(req_skills) - fuzzy_matched)[:6]

        candidate_summary = f"""
        Name: {candidate.get('name','Candidate')}
        Experience: {candidate.get('total_experience_years',0)} years
        Seniority: {candidate.get('seniority_level','')}
        Career Trajectory: {candidate.get('career_trajectory','Unknown')}
        Skills: {', '.join(candidate.get('skills',[])[:10])}
        """

        jd_summary = f"""
        Role: {jd.get('role_title','')}
        Responsibilities: {', '.join(jd.get('role_responsibilities',[])[:6])}
        Minimum Experience: {jd.get('minimum_experience_years',0)} years
        """

        prompt = f"""
Write VERY SHORT recruiter insights.

RULES:
• MAX 100 words
• ONE sentence only
• Focus on hiring decision

Return JSON:

{{
 "strength_summary":"text",
 "risk_summary":"text"
}}

Candidate:
{candidate_summary}

Job:
{jd_summary}

Matched Skills: {', '.join(matched)}
Missing Skills: {', '.join(missing)}
"""
        resp = model.generate_content(prompt)
        data = safe_extract_json(resp.text)

        if not data:
            raise Exception("Invalid AI response")

        return {
            "strength_summary": data.get("strength_summary",""),
            "risk_summary": data.get("risk_summary","")
        }

    except Exception:

        # 🔥 HARD FALLBACK (deterministic recruiter logic)
        strengths = []
        risks = []

        if matched:
            strengths.append(f"- Strong alignment in {', '.join(matched[:3])}")

        if candidate.get("career_trajectory") == "Rising":
            strengths.append("- Positive career growth trend")

        if missing:
            risks.append(f"- Missing key skills like {', '.join(missing[:3])}")

        if candidate.get("total_experience_years",0) < jd.get("minimum_experience_years",0):
            risks.append("- Experience slightly below requirement")

        return {
             "strength_summary": " ".join(strengths) if strengths else "General role alignment",
            "risk_summary": " ".join(risks) if risks else "No major risks identified"
        }

############################################################
# HEADER
############################################################

st.markdown('<div class="main-header">🧠 NextHire AI</div>', unsafe_allow_html=True)

col1,col2 = st.columns([1,1])

with col1:
    st.markdown("### 📄 Upload Resumes")
    uploaded_files = st.file_uploader("",accept_multiple_files=True,type=["pdf","docx"],label_visibility="collapsed")

with col2:
    st.markdown("### 📋 Job Description")
    jd_text = st.text_area("",height=220,placeholder="Paste full JD here...",label_visibility="collapsed")


############################################################
# ANALYZE
############################################################

if st.button("🔍 Analyze & Rank",type="primary",use_container_width=True,disabled=not(uploaded_files and jd_text)):

    progress=st.progress(0)
    status=st.empty()

    with st.spinner("Parsing resumes..."):
        candidates=[]
        total_files=len(uploaded_files)

        for i,file in enumerate(uploaded_files):
            progress.progress(float((i+1)/total_files))
            parsed=parse_resume(file.getvalue(),file.name,f"r{i+1}")
            if parsed:
                candidates.append(parsed)

        status.text("Parsing JD...")
        parsed_jd=parse_jd_with_gemini(jd_text)

    progress.empty()
    status.empty()

    if not candidates or not parsed_jd:
        st.error("Parsing failed.")
        st.stop()

    ########################################################
    # NORMALIZE + SCORE (UNCHANGED)
    ########################################################

    with st.spinner("Scoring..."):
        for c in candidates:
            c["skills"]=normalize_skills_llm(c.get("skills",[]))
            c["career_trajectory"] = classify_career_trajectory(c)

        candidates,parsed_jd=normalize_data(candidates,parsed_jd)
        jd_emb=EMBED_MODEL.encode(build_embedding_text(parsed_jd,is_jd=True))

        for c in candidates:
            c_emb=EMBED_MODEL.encode(build_embedding_text(c))
            c["score"]=calculate_score(c,parsed_jd,jd_emb,c_emb)
            
            c["fit_label"] = get_fit_label(c["score"])
            
            predictor = generate_interview_predictor(c, parsed_jd)
            c["strength_summary"] = predictor.get("strength_summary", [])
            c["risk_summary"] = predictor.get("risk_summary", [])
            
            c["confidence_level"] = calculate_confidence_level(c)
            
            c["missing_skills"]=list(set(parsed_jd.get("required_skills",[]))-set(c.get("skills",[])))

    candidates=sorted(candidates,key=lambda x:x["score"],reverse=True)
    batch_skill_gaps = compute_batch_skill_gaps(candidates)

        # ================= HR EXPORT =================
    st.markdown('<div class="section-box">', unsafe_allow_html=True)

    st.markdown("### 📥 Export Hiring Report")

    excel_data = generate_excel(candidates)

    st.download_button(
        label="⬇ Download Hiring Report (Excel)",
        data=excel_data,
        file_name=f"Hiring_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True
    )

    st.markdown("</div>", unsafe_allow_html=True)

    ########################################################
    # STICKY KPI DASHBOARD
    ########################################################

    st.markdown('<div class="section-box">', unsafe_allow_html=True)

    m1,m2,m3 = st.columns(3)
    m1.metric("👥 Total Candidates", len(candidates))
    m2.metric("🏆 Best Match", f"{candidates[0]['score']:.1f}%")
    m3.metric("📉 Min Match", f"{candidates[-1]['score']:.1f}%")

    st.markdown("</div>", unsafe_allow_html=True)

    ########################################################
    # LINKEDIN ENTERPRISE CARDS
    ########################################################

    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    
    st.markdown("### 🏆 Ranked Candidates")
    
    def KPI(title,value,icon,color):
        st.markdown(f"""
        <div class="kpi-card {color}">
            <div class="kpi-title">{icon} {title}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,unsafe_allow_html=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

    # ================= BATCH SKILL GAP INSIGHT =================

    if batch_skill_gaps:

        st.markdown('<div class="section-box">', unsafe_allow_html=True)

        st.markdown("### 📊 Talent Pool Insight — Top Missing Skills")

        tags = ""
        for skill, count in batch_skill_gaps:
            tags += f'<span class="skill-tag missing">{skill} ({count})</span>'

        st.markdown(tags, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)
    
    RANK_COLORS = [
    "#16a34a",  # 🥇 Strong Hire Green
    "#2563eb",  # 🥈 Blue
    "#f59e0b",  # 🥉 Amber
    "#7c3aed",  # Purple
    "#6b7280",  # Grey
    ]
    
    for idx,c in enumerate(candidates):

        score=c["score"]
        rank_color=RANK_COLORS[idx] if idx<len(RANK_COLORS) else "#888"
        
        req_skills = parsed_jd.get("required_skills",[])
        cand_skills = c.get("skills",[])

        matched = fuzzy_skill_match(req_skills, cand_skills)

        skills_pct = (len(matched) / max(len(req_skills),1)) * 100

        candidate_exp = c.get("total_experience_years",0)
        jd_min_exp = parsed_jd.get("minimum_experience_years",0)

        if jd_min_exp == 0:
            exp_pct = 60
        else:
            exp_pct = max(
                min(candidate_exp / jd_min_exp,1)*100,
                15
            )

        bucket_label = classify_hiring_bucket(score, skills_pct)
        c["bucket_label"] = bucket_label

        banner_html=f"""
        <div class='rank-banner'
        style='background:linear-gradient(90deg,{rank_color},{rank_color}CC);'>
        #{idx+1} • {c.get('name','Candidate')} — {score:.1f}% Match
        </div>
        """

        name_display = c.get('name','Candidate')

        trajectory = c.get("career_trajectory","Unknown")
        recommendation = c.get("bucket_label","—")
        confidence = c.get("confidence_level","Medium")

        # Risk label logic (simple HR-friendly wording)
        risk_label = "Low Risk" if confidence=="High" else "Medium Risk" if confidence=="Medium" else "Higher Risk"

        header_title = (
            f"#{idx+1} | {name_display} | "
            f"{score:.0f}% | Skills {skills_pct:.0f}% | "
            f"{c.get('total_experience_years',0)} yrs | "
            f"{trajectory} | {risk_label} | {recommendation}"
        )

        with st.expander(header_title, expanded=(idx<2)):

            st.markdown(banner_html,unsafe_allow_html=True)

            ################################################
            # KPI ROW
            ################################################
            k1,k2,k3,k4,k5=st.columns(5)

            with k1: KPI("Overall",f"{score:.1f}% • {c.get('fit_label','')}","⭐","kpi-green")
            with k2: KPI("Skills Fit",f"{skills_pct:.0f}%","🧠","kpi-blue")
            with k3: KPI("Experience",f"{exp_pct:.0f}%","💼","kpi-orange")
            with k4: KPI("Education","Good","🎓","kpi-purple")
            with k5: KPI("Recommendation",c.get("bucket_label","—"),"🏆","kpi-red")

            ################################################
            # MAIN GRID
            ################################################
            left,mid,right=st.columns([1,1,1])

            # Candidate KPI PANEL
            with left:
                st.markdown("### 👤 Candidate")
                KPI("Email",c.get("email","—"),"📧","kpi-blue")
                KPI("Phone", c.get("phone","—"), "📞", "kpi-green")
                KPI("Location",c.get("location","—"),"📍","kpi-purple")
                KPI("Level",c.get("seniority_level","—"),"🎯","kpi-green")
                KPI("Experience",f"{c.get('total_experience_years',0)} yrs","💼","kpi-orange")

            # Skill Radar
            # 🔥 ENTERPRISE MULTI-AXIS RADAR
            with mid:
                st.markdown("### 📊 Candidate Fit Radar")
                
                st.caption("AI multi-dimensional hiring evaluation")

                radar_fig = build_enterprise_radar(
                    score,
                    skills_pct,
                    exp_pct,
                    parsed_jd,
                    c
                )

                st.plotly_chart(radar_fig, use_container_width=True)
            # AI Insights KPI STYLE
            with right:
                st.markdown("### 🧠 AI Interview Predictor")

                # ================= STRENGTH SUMMARY =================
                st.markdown("#### 🟢 Why Consider")

                st.markdown(
                    f"""
                    <div class='insight-kpi kpi-card kpi-green'>
                        {c.get("strength_summary","")}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # ================= RISK SUMMARY =================
                st.markdown("#### 🔴 Potential Risks")

                st.markdown(
                    f"""
                    <div class='insight-kpi kpi-card kpi-orange'>
                        {c.get("risk_summary","")}
                    </div>
                    """,
                    unsafe_allow_html=True
                )       

            ################################################
            # SKILL GAP KPI
            ################################################
            st.markdown("### 🎯 Skill Gap Analysis")
            
            req_skills = parsed_jd.get("required_skills",[])
            cand_skills = c.get("skills",[])

            matched = fuzzy_skill_match(req_skills, cand_skills)
            missing = set(req_skills) - matched

            tags=""
            for s in list(matched)[:8]:
                tags+=f'<span class="skill-tag matched">{s}</span>'
            for s in list(missing)[:8]:
                tags+=f'<span class="skill-tag missing">{s}</span>'

            st.markdown(tags,unsafe_allow_html=True)

st.caption("Powered by Gemini 2.5 Flash • BGE embeddings • Enterprise Recruiter UI")
