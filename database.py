import sqlite3

def get_db_connection():
    conn = sqlite3.connect('users.db')
    conn.row_factory = sqlite3.Row
    return conn

def create_db():
    conn = get_db_connection()
    c = conn.cursor()

    # 1. Users Table
    c.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT,
        is_verified INTEGER DEFAULT 0,
        auth_provider TEXT DEFAULT 'local',
        google_id TEXT,
        is_admin INTEGER DEFAULT 0
    )
    ''')

    # 2. Interview Sessions Table
    c.execute('''
        CREATE TABLE IF NOT EXISTS interview_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            level TEXT NOT NULL,
            interview_type TEXT,
            started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')

    # 3. Interview Results Table
    c.execute('''
        CREATE TABLE IF NOT EXISTS interview_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            user_id INTEGER NOT NULL,
            question_no INTEGER,
            role TEXT NOT NULL,
            level TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            rating TEXT NOT NULL,
            score INTEGER NOT NULL,
            feedback TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES interview_sessions(id),
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')

    # 4. Emotion Logs Table
    c.execute('''
        CREATE TABLE IF NOT EXISTS emotion_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            question_no INTEGER NOT NULL,
            dominant_emotion TEXT NOT NULL,
            confidence REAL,
            happy REAL,
            sad REAL,
            angry REAL,
            fearful REAL,
            surprised REAL,
            neutral REAL,
            disgusted REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES interview_sessions(id),
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')

        # 5. Session Reports Table
    c.execute('''
        CREATE TABLE IF NOT EXISTS session_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER UNIQUE NOT NULL,
            user_id INTEGER NOT NULL,
            overall_score REAL,
            overall_rating TEXT,
            summary TEXT,
            strengths TEXT,
            weaknesses TEXT,
            recommendations TEXT,
            emotion_summary TEXT,
            final_verdict TEXT,
            report_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES interview_sessions(id),
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')

    # --- Database Migrations (Ensures columns exist) ---
    c.execute("PRAGMA table_info(users)")
    user_columns = [row[1] for row in c.fetchall()]
    if "is_verified" not in user_columns:
        c.execute("ALTER TABLE users ADD COLUMN is_verified INTEGER DEFAULT 0")
    if "auth_provider" not in user_columns:
        c.execute("ALTER TABLE users ADD COLUMN auth_provider TEXT DEFAULT 'local'")
    if "google_id" not in user_columns:
        c.execute("ALTER TABLE users ADD COLUMN google_id TEXT")
    if "is_admin" not in user_columns:
        c.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER DEFAULT 0")

    c.execute("PRAGMA table_info(interview_results)")
    res_columns = [row[1] for row in c.fetchall()]
    if "feedback" not in res_columns:
        c.execute("ALTER TABLE interview_results ADD COLUMN feedback TEXT")
     # 🔥 AUTO ADMIN SET
    ADMIN_EMAIL = "sa4552279@gmail.com"
    c.execute("UPDATE users SET is_admin = 1, is_verified = 1 WHERE email = ?", (ADMIN_EMAIL,))

    conn.commit()
    conn.close()

# -----------------------------
# ADMIN FUNCTIONS
# -----------------------------

def make_admin(email):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("UPDATE users SET is_admin = 1 WHERE email = ?", (email,))
    conn.commit()
    conn.close()

def get_all_users_with_stats():
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''
        SELECT u.id, u.name, u.email, u.is_verified, u.auth_provider,
        (SELECT COUNT(*) FROM interview_sessions WHERE user_id = u.id) as session_count,
        (SELECT AVG(score) FROM interview_results WHERE user_id = u.id) as avg_score
        FROM users u
        WHERE u.is_admin = 0
    ''')
    users = c.fetchall()
    conn.close()
    return users

def get_global_stats():
    conn = get_db_connection()
    c = conn.cursor()
    stats = {}
    stats['total_users'] = c.execute("SELECT COUNT(*) FROM users WHERE is_admin=0").fetchone()[0]
    stats['total_sessions'] = c.execute("SELECT COUNT(*) FROM interview_sessions").fetchone()[0]
    stats['total_answers'] = c.execute("SELECT COUNT(*) FROM interview_results").fetchone()[0]
    avg = c.execute("SELECT AVG(score) FROM interview_results").fetchone()[0]
    stats['avg_score'] = round(avg, 2) if avg else 0
    conn.close()
    return stats

# -----------------------------
# SESSION & RESULT RETRIEVAL
# -----------------------------

def get_sessions_with_summaries(user_id):
    conn = get_db_connection()
    c = conn.cursor()

    c.execute('''
        SELECT 
            s.id,
            s.user_id,
            s.role,
            s.level,
            s.interview_type,
            s.started_at,

            COUNT(r.id) AS total_questions,
            ROUND(COALESCE(AVG(r.score), 0), 2) AS average_score,

            (
                SELECT el.dominant_emotion
                FROM emotion_logs el
                WHERE el.session_id = s.id
                GROUP BY el.dominant_emotion
                ORDER BY COUNT(*) DESC
                LIMIT 1
            ) AS dominant_emotion

        FROM interview_sessions s
        LEFT JOIN interview_results r 
            ON r.session_id = s.id

        WHERE s.user_id = ?

        GROUP BY 
            s.id, s.user_id, s.role, s.level, s.interview_type, s.started_at

        ORDER BY s.started_at DESC
    ''', (user_id,))

    sessions = c.fetchall()
    conn.close()
    return sessions

def get_results_by_session(session_id):
    """Fetch detailed Q&A for one specific session."""
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''
        SELECT * FROM interview_results 
        WHERE session_id = ? 
        ORDER BY question_no ASC
    ''', (session_id,))
    results = c.fetchall()
    conn.close()
    return results

def get_session_emotion_summary(session_id):
    """Calculate dominant emotion and confidence across an entire session."""
    conn = get_db_connection()
    c = conn.cursor()
    # Find the most frequent dominant_emotion
    c.execute('''
        SELECT dominant_emotion, COUNT(*) as count, AVG(confidence) as avg_conf
        FROM emotion_logs 
        WHERE session_id = ? 
        GROUP BY dominant_emotion 
        ORDER BY count DESC LIMIT 1
    ''', (session_id,))
    row = c.fetchone()
    conn.close()
    
    if row:
        return {
            "dominant": row['dominant_emotion'],
            "confidence": round(row['avg_conf'] * 100, 1)
        }
    return {"dominant": "Neutral", "confidence": 0}

# -----------------------------
# USER MANAGEMENT
# -----------------------------

def create_user(name, email, hashed_password, is_verified=0, auth_provider='local', google_id=None):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute(
        "INSERT INTO users (name, email, password, is_verified, auth_provider, google_id, is_admin) VALUES (?, ?, ?, ?, ?, ?, 0)",
        (name, email, hashed_password, is_verified, auth_provider, google_id)
    )
    conn.commit()
    conn.close()

def create_google_user(name, email, google_id):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute(
        "INSERT INTO users (name, email, password, is_verified, auth_provider, google_id, is_admin) VALUES (?, ?, ?, ?, ?, ?, 0)",
        (name, email, "GOOGLE_AUTH", 1, 'google', google_id)
    )
    conn.commit()
    user_id = c.lastrowid
    conn.close()
    return user_id

def get_user_by_email(email):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE email = ?", (email,))
    user = c.fetchone()
    conn.close()
    return user

def get_user_by_id(user_id):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    user = c.fetchone()
    conn.close()
    return user

def delete_user_account(user_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    # Cascade delete manual (SQLite doesn't always have FK cascade enabled)
    cursor.execute("DELETE FROM emotion_logs WHERE user_id = ?", (user_id,))
    cursor.execute("DELETE FROM interview_results WHERE user_id = ?", (user_id,))
    cursor.execute("DELETE FROM interview_sessions WHERE user_id = ?", (user_id,))
    cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()

# -----------------------------
# INTERVIEW OPERATIONS
# -----------------------------

def create_interview_session(user_id, role, level, interview_type):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('INSERT INTO interview_sessions (user_id, role, level, interview_type) VALUES (?, ?, ?, ?)', 
              (user_id, role, level, interview_type))
    conn.commit()
    session_id = c.lastrowid
    conn.close()
    return session_id

def save_interview_result(session_id, user_id, question_no, role, level, question, answer, rating, score, feedback):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''
        INSERT INTO interview_results
        (session_id, user_id, question_no, role, level, question, answer, rating, score, feedback)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (session_id, user_id, question_no, role, level, question, answer, rating, score, feedback))
    conn.commit()
    conn.close()

def save_emotion_log(session_id, user_id, question_no, dominant_emotion, confidence, expressions):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''
        INSERT INTO emotion_logs
        (session_id, user_id, question_no, dominant_emotion, confidence,
         happy, sad, angry, fearful, surprised, neutral, disgusted)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        session_id, user_id, question_no, dominant_emotion, confidence,
        expressions.get("happy", 0), expressions.get("sad", 0), expressions.get("angry", 0),
        expressions.get("fearful", 0), expressions.get("surprised", 0),
        expressions.get("neutral", 0), expressions.get("disgusted", 0)
    ))
    conn.commit()
    conn.close()

def get_user_stats(user_id):
    conn = get_db_connection()
    c = conn.cursor()
    res = {}
    res['total_interviews'] = c.execute('SELECT COUNT(*) FROM interview_sessions WHERE user_id = ?', (user_id,)).fetchone()[0]
    res['total_answers'] = c.execute('SELECT COUNT(*) FROM interview_results WHERE user_id = ?', (user_id,)).fetchone()[0]
    avg = c.execute('SELECT AVG(score) FROM interview_results WHERE user_id = ?', (user_id,)).fetchone()[0]
    res['avg_score'] = round(avg, 2) if avg else 0
    res['strong_count'] = c.execute('SELECT COUNT(*) FROM interview_results WHERE user_id = ? AND rating = "Strong"', (user_id,)).fetchone()[0]
    res['average_count'] = c.execute('SELECT COUNT(*) FROM interview_results WHERE user_id = ? AND rating = "Average"', (user_id,)).fetchone()[0]
    res['weak_count'] = c.execute('SELECT COUNT(*) FROM interview_results WHERE user_id = ? AND rating = "Weak"', (user_id,)).fetchone()[0]
    conn.close()
    return res

def get_admin_user_details(user_id):
    conn = get_db_connection()
    c = conn.cursor()

    user = c.execute("""
        SELECT id, name, email, is_verified, auth_provider
        FROM users
        WHERE id = ? AND is_admin = 0
    """, (user_id,)).fetchone()

    sessions = c.execute("""
        SELECT 
            s.id,
            s.role,
            s.level,
            s.interview_type,
            s.started_at,
            COUNT(r.id) AS total_questions,
            ROUND(AVG(r.score), 2) AS average_score,
            (
                SELECT el.dominant_emotion
                FROM emotion_logs el
                WHERE el.session_id = s.id
                GROUP BY el.dominant_emotion
                ORDER BY COUNT(*) DESC
                LIMIT 1
            ) AS dominant_emotion
        FROM interview_sessions s
        LEFT JOIN interview_results r ON r.session_id = s.id
        WHERE s.user_id = ?
        GROUP BY s.id
        ORDER BY s.started_at DESC
    """, (user_id,)).fetchall()

    conn.close()
    return user, sessions

# -----------------------------
# OTHER HELPERS
# -----------------------------

def verify_user_email(email):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("UPDATE users SET is_verified = 1 WHERE email = ?", (email,))
    conn.commit()
    conn.close()

def update_user_password(email, hashed_password):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("UPDATE users SET password = ? WHERE email = ?", (hashed_password, email))
    conn.commit()
    conn.close()

def update_user_name(user_id, new_name):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("UPDATE users SET name = ? WHERE id = ?", (new_name, user_id))
    conn.commit()
    conn.close()

def get_user_results_history(user_id):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('SELECT created_at, score, role FROM interview_results WHERE user_id = ? ORDER BY created_at ASC LIMIT 10', (user_id,))
    hist = c.fetchall()
    conn.close()
    return hist

def get_user_by_google_id(google_id):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE google_id = ?", (google_id,))
    user = c.fetchone()
    conn.close()
    return user

def get_results_by_user(user_id):
    conn = get_db_connection()
    c = conn.cursor()

    c.execute('''
        SELECT *
        FROM interview_results
        WHERE user_id = ?
        ORDER BY created_at DESC
    ''', (user_id,))

    results = c.fetchall()
    conn.close()
    return results

def save_session_report(
    session_id,
    user_id,
    overall_score,
    overall_rating,
    summary,
    strengths,
    weaknesses,
    recommendations,
    emotion_summary,
    final_verdict,
    report_json
):
    conn = get_db_connection()
    c = conn.cursor()

    c.execute('''
        INSERT OR REPLACE INTO session_reports
        (
            session_id,
            user_id,
            overall_score,
            overall_rating,
            summary,
            strengths,
            weaknesses,
            recommendations,
            emotion_summary,
            final_verdict,
            report_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        session_id,
        user_id,
        overall_score,
        overall_rating,
        summary,
        strengths,
        weaknesses,
        recommendations,
        emotion_summary,
        final_verdict,
        report_json
    ))

    conn.commit()
    conn.close()


def get_session_report(session_id, user_id):
    conn = get_db_connection()
    c = conn.cursor()

    c.execute('''
        SELECT *
        FROM session_reports
        WHERE session_id = ? AND user_id = ?
    ''', (session_id, user_id))

    report = c.fetchone()
    conn.close()
    return report


def get_session_with_details(session_id, user_id):
    conn = get_db_connection()
    c = conn.cursor()

    c.execute('''
        SELECT *
        FROM interview_sessions
        WHERE id = ? AND user_id = ?
    ''', (session_id, user_id))

    session_data = c.fetchone()
    conn.close()
    return session_data