import os
import json
import re
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


# -----------------------------
# JSON Helper
# -----------------------------
def extract_json(text):
    """
    Safely extract JSON from AI response.
    Handles cases where model accidentally returns markdown/code fences.
    """
    if not text:
        return None

    text = text.strip()

    # Remove markdown code fences if present
    text = re.sub(r"^```json", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^```", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    # Try extracting first JSON object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return None

    return None


# -----------------------------
# Question Generation
# -----------------------------
def generate_question_ai(role, level, interview_type, question_no, previous_questions=None):
    previous_questions = previous_questions or []

    prompt = f"""
You are an expert interview question generator.

Generate exactly ONE interview question.

Candidate details:
- Role: {role}
- Level: {level}
- Interview Type: {interview_type}
- Question Number: {question_no}

Previously asked questions:
{previous_questions}

Rules:
- Return only one question
- The question must match the role and level
- Avoid repeating previous questions
- Keep it professional and interview-ready
- Do not add numbering
- Do not add explanation
"""

    response = client.responses.create(
        model=OPENAI_MODEL,
        input=prompt
    )

    return response.output_text.strip()


# -----------------------------
# Invalid Answer Detection
# -----------------------------
def is_invalid_answer(answer):
    if not answer:
        return True

    ans = answer.lower().strip()

    invalid_phrases = [
        # Basic refusal
        "i don't know", "i dont know", "dont know", "don't know",
        "no idea", "i have no idea", "not sure", "i am not sure",
        "cant say", "cannot say", "no answer", "no response",
        "nothing", "no", "none", "n/a", "na",

        # Refusal / skipping
        "skip", "pass", "leave it", "next question",
        "i will not answer", "i wont answer", "not answering",
        "i don't want to answer", "i dont want to answer",
        "i refuse", "i refuse to answer",

        # Irrelevant / nonsense
        "asdf", "qwerty", "blah", "random", "abc", "xyz",
        "test", "testing", "hello", "hi", "ok", "okay",
        "hmm", "hmmm", "uh", "uhh", "umm", "ummm",

        # Abuse / trolling
        "get out", "shut up", "stupid question",
        "what nonsense", "this is stupid", "this is dumb",
        "nonsense", "bullshit",

        # Short useless replies
        "yes", "yeah", "yep", "nope", "nah",
        "maybe", "possibly", "i guess",

        # Repetitive junk
        "aaaa", "bbbb", "cccc", "1111", "0000",

        # Emojis only / text noise
        "😂", "🤣", "😅", "lol", "lmao", "rofl",

        # Generic avoidance
        "i forgot", "i can't remember", "i cant remember",
        "not prepared", "i am not prepared",
        "no preparation", "not studied",

        # Off-topic generic replies
        "it depends", "many factors", "varies", "not fixed",
        "different cases", "different situations"
    ]

    if len(ans) < 8:
        return True

    if ans in invalid_phrases:
        return True

    for phrase in invalid_phrases:
        if phrase in ans and len(ans) < 40:
            return True

    return False


# -----------------------------
# Per-Question AI Evaluation
# -----------------------------
def evaluate_answer_ai(role, level, interview_type, question, answer):
    if is_invalid_answer(answer):
        return {
            "rating": "Weak",
            "score": 0,
            "feedback": "Your answer was invalid or not relevant to the question. Please answer the question directly."
        }

    prompt = f"""
You are a strict interview evaluator.

Evaluate the candidate's answer ONLY based on correctness and relevance to the question.

Role: {role}
Level: {level}
Interview Type: {interview_type}
Question: {question}
Candidate Answer: {answer}

Return only valid JSON in this exact format:
{{
  "rating": "Weak",
  "score": 0,
  "feedback": "Your answer is not relevant to the question."
}}

Strict Rules:
- If the answer is irrelevant, abusive, empty, refusal, joke, random text, or says "I don't know", score MUST be 0.
- If the answer does not directly address the question, score MUST be 0.
- If the answer is very vague with no useful explanation, score must be 1 or 2 only.
- Give 3-4 only if the answer has a small correct idea but is mostly incomplete.
- Give 5-6 only if partially correct.
- Give 7-8 only if mostly correct with good explanation.
- Give 9-10 only if technically strong, clear, and complete.
- rating must be one of: Weak, Average, Strong.
- Score must be integer from 0 to 10.
- Do NOT give sympathy marks.
- Do NOT reward confidence if content is wrong.
- Feedback must be short, clear, and constructive.
- Return JSON only.
"""

    response = client.responses.create(
        model=OPENAI_MODEL,
        input=prompt
    )

    text = response.output_text.strip()
    result = extract_json(text)

    if not result:
        return {
            "rating": "Weak",
            "score": 0,
            "feedback": "Your answer could not be evaluated properly. Please provide a relevant answer."
        }

    try:
        score = int(result.get("score", 0))

        if score < 0:
            score = 0
        if score > 10:
            score = 10

        if score <= 3:
            rating = "Weak"
        elif score <= 6:
            rating = "Average"
        else:
            rating = "Strong"

        return {
            "rating": rating,
            "score": score,
            "feedback": result.get(
                "feedback",
                "Your answer needs to be more relevant and complete."
            )
        }

    except Exception:
        return {
            "rating": "Weak",
            "score": 0,
            "feedback": "Your answer could not be evaluated properly. Please provide a relevant answer."
        }


# -----------------------------
# Final Session Report Generator
# -----------------------------
def generate_session_report_ai(
    role,
    level,
    interview_type,
    answers,
    average_score,
    emotion_summary=None
):
    """
    Generate complete AI interview report after a full session.

    answers format expected:
    [
        {
            "question_no": 1,
            "question": "...",
            "answer": "...",
            "score": 7,
            "rating": "Strong",
            "feedback": "..."
        }
    ]

    emotion_summary format expected:
    {
        "dominant": "neutral",
        "confidence": 82.5
    }
    """

    emotion_summary = emotion_summary or {
        "dominant": "Not Available",
        "confidence": 0
    }

    if not answers:
        return {
            "overall_score": 0,
            "overall_rating": "Weak",
            "summary": "No answers were submitted for this interview session.",
            "strengths": ["No clear strengths could be identified because no valid answers were submitted."],
            "weaknesses": ["The candidate did not provide enough interview responses for evaluation."],
            "recommendations": ["Attempt a complete interview session with detailed answers."],
            "emotion_summary": "Emotion data was not available for this session.",
            "question_wise_summary": [],
            "final_verdict": "Insufficient data to evaluate the candidate."
        }

    answers_json = json.dumps(answers, indent=2, ensure_ascii=False)
    emotion_json = json.dumps(emotion_summary, indent=2, ensure_ascii=False)

    prompt = f"""
You are a professional AI interview coach and evaluator.

Generate a complete interview performance report based on the full interview session.

Candidate Session:
- Role: {role}
- Level: {level}
- Interview Type: {interview_type}
- Average Score: {average_score}/10

Question-wise evaluations:
{answers_json}

Emotion analysis:
{emotion_json}

Return ONLY valid JSON in this exact structure:

{{
  "overall_score": 0,
  "overall_rating": "Weak",
  "summary": "Short professional summary of the candidate's overall performance.",
  "strengths": [
    "Strength 1",
    "Strength 2",
    "Strength 3"
  ],
  "weaknesses": [
    "Weakness 1",
    "Weakness 2",
    "Weakness 3"
  ],
  "recommendations": [
    "Recommendation 1",
    "Recommendation 2",
    "Recommendation 3"
  ],
  "emotion_summary": "Short explanation of the candidate's observed emotional behavior.",
  "question_wise_summary": [
    {{
      "question_no": 1,
      "score": 0,
      "rating": "Weak",
      "comment": "Short analysis for this answer."
    }}
  ],
  "final_verdict": "Final interview readiness verdict."
}}

Strict Rules:
- overall_score must be numeric from 0 to 10.
- overall_rating must be one of: Weak, Average, Strong, Excellent.
- If average_score is below 4, rating should usually be Weak.
- If average_score is 4 to 6.9, rating should usually be Average.
- If average_score is 7 to 8.4, rating should usually be Strong.
- If average_score is 8.5 or above, rating should usually be Excellent.
- Strengths, weaknesses, and recommendations must be arrays.
- question_wise_summary must include every question from the session.
- Be honest and strict.
- Do not exaggerate performance.
- Do not include markdown.
- Do not include text outside JSON.
"""

    try:
        response = client.responses.create(
            model=OPENAI_MODEL,
            input=prompt
        )

        text = response.output_text.strip()
        report = extract_json(text)

        if not report:
            raise ValueError("AI returned malformed report JSON.")

        overall_score = float(report.get("overall_score", average_score))

        if overall_score < 0:
            overall_score = 0
        if overall_score > 10:
            overall_score = 10

        if overall_score < 4:
            overall_rating = "Weak"
        elif overall_score < 7:
            overall_rating = "Average"
        elif overall_score < 8.5:
            overall_rating = "Strong"
        else:
            overall_rating = "Excellent"

        return {
            "overall_score": round(overall_score, 2),
            "overall_rating": overall_rating,
            "summary": report.get(
                "summary",
                "The candidate completed the interview session and received a structured evaluation."
            ),
            "strengths": report.get("strengths", []),
            "weaknesses": report.get("weaknesses", []),
            "recommendations": report.get("recommendations", []),
            "emotion_summary": report.get(
                "emotion_summary",
                "Emotion data was limited or unavailable for this session."
            ),
            "question_wise_summary": report.get("question_wise_summary", []),
            "final_verdict": report.get(
                "final_verdict",
                "The candidate should review feedback and continue practicing."
            )
        }

    except Exception as e:
        print("❌ AI SESSION REPORT ERROR:", e)

        fallback_rating = "Weak"
        if average_score >= 8.5:
            fallback_rating = "Excellent"
        elif average_score >= 7:
            fallback_rating = "Strong"
        elif average_score >= 4:
            fallback_rating = "Average"

        return {
            "overall_score": round(float(average_score or 0), 2),
            "overall_rating": fallback_rating,
            "summary": "The interview report was generated using fallback logic because the AI report response could not be processed.",
            "strengths": [
                "Some answers showed effort and relevance to the interview questions."
            ],
            "weaknesses": [
                "Some answers may need more detail, structure, and examples."
            ],
            "recommendations": [
                "Use the STAR method for behavioral answers.",
                "Add real project examples where possible.",
                "Revise weak technical concepts and practice concise explanations."
            ],
            "emotion_summary": f"Dominant emotion: {emotion_summary.get('dominant', 'Not Available')} with confidence {emotion_summary.get('confidence', 0)}%.",
            "question_wise_summary": [
                {
                    "question_no": item.get("question_no"),
                    "score": item.get("score"),
                    "rating": item.get("rating"),
                    "comment": item.get("feedback", "Review this answer for clarity and completeness.")
                }
                for item in answers
            ],
            "final_verdict": "The candidate should continue practicing and focus on improving weak areas before the final interview."
        }