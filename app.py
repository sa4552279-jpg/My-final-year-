from flask import Flask, render_template, request, redirect, session, jsonify, flash, url_for
from werkzeug.security import generate_password_hash, check_password_hash
from ai_service import generate_question_ai, evaluate_answer_ai, generate_session_report_ai
from dotenv import load_dotenv
from functools import wraps
import os
import json
import base64

# -----------------------------
# DeepFace Optional Safe Import
# -----------------------------
DEEPFACE_AVAILABLE = False
try:
    from deepface import DeepFace
    import numpy as np
    import cv2
    DEEPFACE_AVAILABLE = True
    print("✅ DeepFace loaded successfully.")
except Exception as _e:
    print(f"⚠️  DeepFace not available (frontend emotion will be used): {_e}")

from flask_mail import Mail, Message
from itsdangerous import URLSafeTimedSerializer, SignatureExpired, BadSignature
from authlib.integrations.flask_client import OAuth

from database import (
    create_db,
    create_user,
    get_user_by_email,
    get_user_by_id,
    update_user_password,
    create_interview_session,
    save_interview_result,
    get_results_by_user,
    get_user_stats,
    get_user_results_history,
    update_user_name,
    delete_user_account,
    save_emotion_log,
    verify_user_email,
    get_user_by_google_id,
    create_google_user,
    get_db_connection,
    get_global_stats,
    get_all_users_with_stats,
    get_admin_user_details,
    get_sessions_with_summaries,
    get_results_by_session,
    get_session_emotion_summary,
    save_session_report,
    get_session_report,
    get_session_with_details
)

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-fallback-secret-key")


# -----------------------------
# Mail Config
# -----------------------------
app.config["MAIL_SERVER"] = "smtp.gmail.com"
app.config["MAIL_PORT"] = 587
app.config["MAIL_USE_TLS"] = True
app.config["MAIL_USERNAME"] = os.getenv("MAIL_USERNAME")
app.config["MAIL_PASSWORD"] = os.getenv("MAIL_PASSWORD")
app.config["MAIL_DEFAULT_SENDER"] = os.getenv("MAIL_USERNAME")

mail = Mail(app)
serializer = URLSafeTimedSerializer(app.secret_key)


# -----------------------------
# Google OAuth Config
# -----------------------------
oauth = OAuth(app)
google = oauth.register(
    name="google",
    client_id=os.getenv("GOOGLE_CLIENT_ID"),
    client_secret=os.getenv("GOOGLE_CLIENT_SECRET"),
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"}
)

create_db()


# -----------------------------
# Decorators
# -----------------------------
def login_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect("/login")
        return func(*args, **kwargs)
    return wrapper


def admin_required(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect("/login")

        user = get_user_by_id(session["user_id"])

        if not user or user["is_admin"] != 1:
            flash("Unauthorized Access: Administrators only.", "error")
            return redirect("/dashboard")

        return func(*args, **kwargs)

    return wrapper


# -----------------------------
# Email Verification Helper
# -----------------------------
def send_verification_email(email):
    token = serializer.dumps(email, salt="email-confirm")
    verify_url = url_for("verify_email", token=token, _external=True)

    subject = "Verify your AI Prep account"
    body = f"""
Hello,

Please verify your email by clicking this link:

{verify_url}

This link will expire in 1 hour.
"""

    msg = Message(subject=subject, recipients=[email], body=body)
    mail.send(msg)


# -----------------------------
# DeepFace Emotion Analyzer (Optional)
# -----------------------------
def analyze_emotion_deepface(image_base64):
    """
    Analyzes emotion using DeepFace backend.
    Returns ("uncertain", 0) if DeepFace is unavailable or fails.
    Frontend face-api.js is the primary/main emotion method.
    """
    if not DEEPFACE_AVAILABLE:
        return "uncertain", 0

    try:
        if not image_base64:
            return "uncertain", 0

        image_data = image_base64.split(",")[1]
        image_bytes = base64.b64decode(image_data)

        np_arr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        result = DeepFace.analyze(
            img,
            actions=['emotion'],
            enforce_detection=False
        )

        emotion = result[0]['dominant_emotion']
        confidence = result[0]['emotion'][emotion]

        return emotion, confidence

    except Exception as e:
        print("DeepFace Error:", e)
        return "uncertain", 0


# -----------------------------
# Simple Fallback Answer Evaluation
# -----------------------------
def evaluate_answer_simple(question, answer):
    answer = answer.lower().strip()

    if len(answer) < 10:
        return {
            "rating": "Weak",
            "score": 2,
            "feedback": "Your answer is too short. Try to explain your point in more detail."
        }

    strong_words = [
        "because", "example", "difference", "process", "method",
        "improve", "used", "helps", "system", "data", "api",
        "database", "model", "learning", "algorithm"
    ]

    matched = sum(1 for word in strong_words if word in answer)

    if matched >= 4:
        return {
            "rating": "Strong",
            "score": 8,
            "feedback": "Good answer. You explained the concept with useful detail."
        }
    elif matched >= 2:
        return {
            "rating": "Average",
            "score": 5,
            "feedback": "Your answer is acceptable, but it needs more clarity and depth."
        }
    else:
        return {
            "rating": "Weak",
            "score": 3,
            "feedback": "Your answer needs improvement. Try using more technical explanation."
        }


# -----------------------------
# Generate / Save Final Session Report
# -----------------------------
def generate_and_save_session_report(session_id, user_id):
    existing_report = get_session_report(session_id, user_id)

    if existing_report:
        return existing_report

    session_data = get_session_with_details(session_id, user_id)

    if not session_data:
        return None

    results = get_results_by_session(session_id)

    answers = []
    total_score = 0

    for row in results:
        score = row["score"] or 0
        total_score += score

        answers.append({
            "question_no": row["question_no"],
            "question": row["question"],
            "answer": row["answer"],
            "score": score,
            "rating": row["rating"],
            "feedback": row["feedback"]
        })

    average_score = round(total_score / len(answers), 2) if answers else 0
    emotion_summary = get_session_emotion_summary(session_id)

    report = generate_session_report_ai(
        role=session_data["role"],
        level=session_data["level"],
        interview_type=session_data["interview_type"],
        answers=answers,
        average_score=average_score,
        emotion_summary=emotion_summary
    )

    save_session_report(
        session_id=session_id,
        user_id=user_id,
        overall_score=report["overall_score"],
        overall_rating=report["overall_rating"],
        summary=report["summary"],
        strengths=json.dumps(report["strengths"]),
        weaknesses=json.dumps(report["weaknesses"]),
        recommendations=json.dumps(report["recommendations"]),
        emotion_summary=report["emotion_summary"],
        final_verdict=report["final_verdict"],
        report_json=json.dumps(report)
    )

    return get_session_report(session_id, user_id)


# -----------------------------
# Basic Routes
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form["name"].strip()
        email = request.form["email"].strip().lower()
        password = request.form["password"]

        if len(password) < 8:
            flash("Password must be at least 8 characters long.", "error")
            return redirect("/signup")

        hashed_password = generate_password_hash(password)

        try:
            create_user(
                name=name,
                email=email,
                hashed_password=hashed_password,
                is_verified=0,
                auth_provider="local"
            )

            try:
                send_verification_email(email)
                flash("Account created. Please check your email to verify your account.", "success")
            except Exception as e:
                print("EMAIL SEND ERROR:", e)
                flash("Account created, but verification email could not be sent. Check mail settings.", "error")

            return redirect("/login")

        except Exception as e:
            print("SIGNUP ERROR:", e)
            flash("Email already exists!", "error")
            return redirect("/signup")

    return render_template("signup.html")


@app.route("/verify-email/<token>")
def verify_email(token):
    try:
        email = serializer.loads(token, salt="email-confirm", max_age=3600)
        verify_user_email(email)
        flash("Email verified successfully. You can now login.", "success")
        return redirect("/login")

    except SignatureExpired:
        flash("Verification link expired.", "error")
        return redirect("/login")

    except BadSignature:
        flash("Invalid verification link.", "error")
        return redirect("/login")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"].strip().lower()
        password = request.form["password"]

        user = get_user_by_email(email)

        if user:
            if user["auth_provider"] == "google":
                flash("This account uses Google login. Please continue with Google.", "error")
                return redirect("/login")

            if user["is_verified"] == 0:
                flash("Please verify your email before login.", "error")
                return redirect("/login")

            stored_password = user["password"]

            if stored_password and check_password_hash(stored_password, password):
                session["user_id"] = user["id"]
                session["user_name"] = user["name"]
                session["user_email"] = user["email"]
                session["is_admin"] = user["is_admin"]

                if user["is_admin"] == 1:
                    return redirect("/admin/dashboard")

                return redirect("/dashboard")

        flash("Login failed. Wrong credentials.", "error")
        return redirect("/login")

    return render_template("login.html")


# -----------------------------
# Google Login
# -----------------------------
@app.route("/google-login")
def google_login():
    redirect_uri = url_for("google_callback", _external=True)
    return google.authorize_redirect(redirect_uri)


@app.route("/google-callback")
def google_callback():
    try:
        token = google.authorize_access_token()
        user_info = token.get("userinfo")

        if not user_info:
            user_info = google.get("https://openidconnect.googleapis.com/v1/userinfo").json()

        google_id = user_info.get("sub")
        email = user_info.get("email")
        name = user_info.get("name") or email.split("@")[0]

        if not google_id or not email:
            flash("Google login failed. Email not found.", "error")
            return redirect("/login")

        user = get_user_by_google_id(google_id)

        if not user:
            existing_user = get_user_by_email(email)

            if existing_user:
                flash("This email already exists. Please login with email/password.", "error")
                return redirect("/login")

            create_google_user(name, email, google_id)
            user = get_user_by_email(email)

        session["user_id"] = user["id"]
        session["user_name"] = user["name"]
        session["user_email"] = user["email"]
        session["is_admin"] = user["is_admin"]

        if user["is_admin"] == 1:
            return redirect("/admin/dashboard")

        return redirect("/dashboard")

    except Exception as e:
        print("GOOGLE LOGIN ERROR:", e)
        flash("Google login failed. Please try again.", "error")
        return redirect("/login")


@app.route("/dashboard")
@login_required
def dashboard():
    user_id = session.get("user_id")
    stats = get_user_stats(user_id)
    return render_template("dashboard.html", stats=stats)


@app.route("/practice")
@login_required
def practice():
    return render_template("practice.html")


# -----------------------------
# Interview Flow
# -----------------------------
@app.route("/start-interview", methods=["POST"])
@login_required
def start_interview():
    role = request.form.get("role")
    interview_type = request.form.get("type")
    level = request.form.get("level")

    user_id = session.get("user_id")

    interview_session_id = create_interview_session(
        user_id=user_id,
        role=role,
        level=level,
        interview_type=interview_type
    )

    session["interview_role"] = role
    session["interview_type"] = interview_type
    session["interview_level"] = level
    session["interview_session_id"] = interview_session_id
    session["current_question_no"] = 1
    session["current_question_text"] = ""
    session["asked_questions"] = []
    session["interview_completed"] = False

    return redirect("/interview")


@app.route("/interview")
@login_required
def interview_page():
    role = session.get("interview_role", "General")
    return render_template("interview.html", role=role)


@app.route("/get_question", methods=["GET"])
@login_required
def get_question():
    role = session.get("interview_role", "General")
    level = session.get("interview_level", "Beginner")
    interview_type = session.get("interview_type", "Technical")
    q_no = session.get("current_question_no", 1)

    max_questions = 5

    if q_no > max_questions:
        session["interview_completed"] = True
        response = jsonify({
            "status": "completed",
            "session_id": session.get("interview_session_id")
        })
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response

    previous_questions = session.get("asked_questions", [])

    try:
        question = generate_question_ai(
            role=role,
            level=level,
            interview_type=interview_type,
            question_no=q_no,
            previous_questions=previous_questions
        )
    except Exception as e:
        print("❌ AI QUESTION ERROR:", e)

        fallback_questions = {
            "AI Engineer": [
                "Explain the difference between supervised and unsupervised learning.",
                "What is overfitting and how can you prevent it?",
                "How do you evaluate a machine learning model?"
            ],
            "Full Stack Developer": [
                "What is the difference between sessionStorage and localStorage?",
                "Explain middleware in Flask or Express.",
                "What is the virtual DOM in React?"
            ],
            "Backend Developer": [
                "What is an API and what are REST principles?",
                "What is the difference between SQL and NoSQL?",
                "How do you design secure backend endpoints?"
            ]
        }

        role_questions = fallback_questions.get(role, [
            "Tell me about yourself.",
            "Why should we hire you?",
            "What are your strengths?"
        ])

        question = role_questions[(q_no - 1) % len(role_questions)]

    previous_questions.append(question)

    session["asked_questions"] = previous_questions
    session["current_question_text"] = question
    session["current_question_no"] = q_no + 1
    session.modified = True

    response = jsonify({
        "status": "success",
        "question": question,
        "question_no": q_no
    })

    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    return response


@app.route("/save-emotion", methods=["POST"])
@login_required
def save_emotion():
    data = request.get_json(silent=True) or {}

    session_id = session.get("interview_session_id")
    user_id = session.get("user_id")
    question_no = data.get("question_no")
    dominant_emotion = data.get("dominant_emotion")
    confidence = data.get("confidence", 0)
    expressions = data.get("expressions", {})

    if not session_id or not user_id or not question_no or not dominant_emotion:
        return jsonify({"status": "error", "message": "Missing emotion data"}), 400

    try:
        save_emotion_log(
            session_id=session_id,
            user_id=user_id,
            question_no=question_no,
            dominant_emotion=dominant_emotion,
            confidence=confidence,
            expressions=expressions
        )
        return jsonify({"status": "saved"})

    except Exception as e:
        print("SAVE EMOTION ERROR:", e)
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/submit-answer", methods=["POST"])
@login_required
def submit_answer():
    try:
        data = request.get_json(silent=True) or {}
        answer = data.get("answer", "").strip()
        image = data.get("image")
        frontend_emotion = data.get("frontend_emotion", {})

        question = session.get("current_question_text", "")
        user_id = session.get("user_id")
        role = session.get("interview_role", "General")
        level = session.get("interview_level", "Beginner")
        interview_type = session.get("interview_type", "Technical")
        interview_session_id = session.get("interview_session_id")
        question_no = session.get("current_question_no", 1) - 1

        if not question:
            return jsonify({"status": "error", "message": "No active question found."}), 400

        if not answer:
            return jsonify({"status": "error", "message": "Answer is empty"}), 400

        if not interview_session_id:
            return jsonify({"status": "error", "message": "Interview session not found."}), 400

        try:
            result = evaluate_answer_ai(
                role=role,
                level=level,
                interview_type=interview_type,
                question=question,
                answer=answer
            )
        except Exception as e:
            print("❌ AI EVALUATION ERROR:", e)
            result = evaluate_answer_simple(question, answer)

        # -----------------------------
        # Emotion: DeepFace (optional) + Frontend fallback
        # Frontend face-api.js is the PRIMARY method.
        # DeepFace is optional backend validation only.
        # -----------------------------
        frontend_dom = frontend_emotion.get("dominant_emotion", "neutral")
        frontend_conf = frontend_emotion.get("confidence", 0)

        final_emotion = frontend_dom
        final_conf = frontend_conf

        if DEEPFACE_AVAILABLE and image:
            deep_emotion, deep_conf = analyze_emotion_deepface(image)
            if deep_conf > 50:
                final_emotion = deep_emotion
                final_conf = deep_conf

        save_interview_result(
            session_id=interview_session_id,
            user_id=user_id,
            question_no=question_no,
            role=role,
            level=level,
            question=question,
            answer=answer,
            rating=result["rating"],
            score=result["score"],
            feedback=result["feedback"]
        )

        try:
            save_emotion_log(
                session_id=interview_session_id,
                user_id=user_id,
                question_no=question_no,
                dominant_emotion=final_emotion,
                confidence=final_conf,
                expressions={}
            )
        except Exception as e:
            print("Emotion save error:", e)

        response = jsonify({
            "status": "success",
            "question": question,
            "answer": answer,
            "rating": result["rating"],
            "score": result["score"],
            "feedback": result["feedback"]
        })

        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"

        return response

    except Exception as e:
        print("❌ SUBMIT ANSWER ERROR:", e)
        return jsonify({
            "status": "error",
            "message": f"Server error: {str(e)}"
        }), 500


# -----------------------------
# Session-Based Results + AI Report
# -----------------------------
@app.route("/view-results")
@login_required
def view_results():
    user_id = session.get("user_id")
    sessions = get_sessions_with_summaries(user_id)

    return render_template(
        "results.html",
        sessions=sessions
    )


@app.route("/session-report/<int:session_id>")
@login_required
def session_report(session_id):
    user_id = session.get("user_id")

    report = generate_and_save_session_report(session_id, user_id)
    session_data = get_session_with_details(session_id, user_id)
    results = get_results_by_session(session_id)
    emotion = get_session_emotion_summary(session_id)

    if not session_data:
        flash("Session not found.", "error")
        return redirect("/view-results")

    if not report:
        flash("Report could not be generated.", "error")
        return redirect("/view-results")

    report_json = {}

    try:
        report_json = json.loads(report["report_json"]) if report["report_json"] else {}
    except Exception:
        report_json = {}

    strengths = json.loads(report["strengths"]) if report["strengths"] else []
    weaknesses = json.loads(report["weaknesses"]) if report["weaknesses"] else []
    recommendations = json.loads(report["recommendations"]) if report["recommendations"] else []

    return render_template(
        "session_report.html",
        session_data=session_data,
        results=results,
        report=report,
        report_json=report_json,
        strengths=strengths,
        weaknesses=weaknesses,
        recommendations=recommendations,
        emotion=emotion
    )


@app.route("/generate-session-report/<int:session_id>", methods=["POST"])
@login_required
def generate_session_report_route(session_id):
    user_id = session.get("user_id")

    report = generate_and_save_session_report(session_id, user_id)

    if not report:
        flash("Unable to generate session report.", "error")
        return redirect("/view-results")

    flash("AI session report generated successfully.", "success")
    return redirect(f"/session-report/{session_id}")


# -----------------------------
# Admin Routes
# -----------------------------
@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    stats = get_global_stats()
    users = get_all_users_with_stats()

    return render_template(
        "admin/dashboard.html",
        stats=stats,
        users=users
    )


@app.route("/admin/users")
@admin_required
def admin_users():
    users = get_all_users_with_stats()

    return render_template(
        "admin/users.html",
        users=users
    )


@app.route("/admin/user/<int:uid>")
@admin_required
def admin_user_details(uid):
    user, sessions = get_admin_user_details(uid)

    if not user:
        flash("User not found.", "error")
        return redirect("/admin/users")

    return render_template(
        "admin/user_details.html",
        user=user,
        sessions=sessions
    )


@app.route("/admin/delete-user/<int:uid>", methods=["POST"])
@admin_required
def admin_delete_user(uid):
    if uid == session.get("user_id"):
        flash("You cannot delete your own admin account.", "error")
        return redirect("/admin/users")

    delete_user_account(uid)
    flash("User deleted successfully.", "success")
    return redirect("/admin/users")


# -----------------------------
# Completed Routes
# -----------------------------
@app.route("/progress")
@login_required
def progress():
    user_id = session.get("user_id")
    stats = get_user_stats(user_id)

    history_rows = get_user_results_history(user_id)

    graph_labels = [row["created_at"].split()[0] for row in history_rows]
    graph_scores = [row["score"] for row in history_rows]

    history_list = [dict(row) for row in reversed(history_rows)]

    return render_template(
        "analytics.html",
        stats=stats,
        history=history_list,
        graph_labels=graph_labels,
        graph_scores=graph_scores
    )


@app.route("/analytics")
@login_required
def analytics_redirect():
    return redirect("/progress")


@app.route("/skills")
@login_required
def skills():
    user_id = session.get("user_id")
    stats = get_user_stats(user_id)

    avg = stats["avg_score"]

    skills_data = {
        "Technical": avg,
        "Communication": min(10, avg + 1) if stats["strong_count"] > 2 else max(0, avg - 1),
        "Problem Solving": avg,
        "Confidence": 8 if stats["total_interviews"] > 3 else 5,
        "Clarity": avg
    }

    badge = "Beginner"

    if avg >= 8:
        badge = "Expert"
    elif avg >= 5:
        badge = "Intermediate"

    return render_template(
        "skills.html",
        skills=skills_data,
        badge=badge,
        total_interviews=stats["total_interviews"]
    )


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    user_id = session.get("user_id")

    if request.method == "POST":

        if "name" in request.form:
            new_name = request.form["name"].strip()

            if new_name:
                update_user_name(user_id, new_name)
                session["user_name"] = new_name
                flash("Profile updated successfully!", "success")
            else:
                flash("Name cannot be empty.", "error")

        old_password = request.form.get("old_password", "").strip()
        new_password = request.form.get("new_password", "").strip()
        confirm_password = request.form.get("confirm_password", "").strip()

        if old_password or new_password or confirm_password:
            user = get_user_by_email(session["user_email"])

            if not user:
                flash("User not found.", "error")
                return redirect("/settings")

            if user["auth_provider"] == "google":
                flash("Google accounts cannot change password here.", "error")
                return redirect("/settings")

            stored_password = user["password"]

            if not stored_password or not check_password_hash(stored_password, old_password):
                flash("Old password is incorrect.", "error")
                return redirect("/settings")

            if len(new_password) < 8:
                flash("New password must be at least 8 characters long.", "error")
                return redirect("/settings")

            if new_password != confirm_password:
                flash("New password and confirm password do not match.", "error")
                return redirect("/settings")

            if old_password == new_password:
                flash("New password cannot be the same as old password.", "error")
                return redirect("/settings")

            hashed_pw = generate_password_hash(new_password)
            update_user_password(session["user_email"], hashed_pw)

            flash("Password updated successfully!", "success")

        return redirect("/settings")

    return render_template("settings.html")


@app.route("/delete-account", methods=["POST"])
@login_required
def delete_account():
    user_id = session.get("user_id")

    delete_user_account(user_id)
    session.clear()

    flash("Your account has been deleted successfully.", "success")
    return redirect("/")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
