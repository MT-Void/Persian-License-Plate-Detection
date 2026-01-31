from flask import Flask, request, redirect, render_template_string, session, send_file
import os
import json
import secrets
from functools import wraps
import glob
from io import BytesIO
from openpyxl import Workbook


PLATES_FILE = "authorized_plates.txt"
CONFIG_FILE = "guard.json"
LOG_DIR = "logs"


app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

# -------------------------
# Templates
# -------------------------
LOGIN_HTML = """
<!doctype html>
<html>
<head>
    <meta charset="utf-8">
    <title>دسترسی به دروازه</title>
    <style>
        body { font-family: Arial, sans-serif; background:#0b1220; color:#e5e7eb; display:flex; height:100vh; align-items:center; justify-content:center; margin:0; direction:rtl;}
        .card { width: 360px; background:#111a2e; border:1px solid #22304f; border-radius: 14px; padding: 18px; box-shadow: 0 6px 24px rgba(0,0,0,.25); direction:rtl;}
        .title { font-size: 20px; font-weight: 700; margin-bottom: 10px; direction:rtl;}
        input { width:100%; padding: 10px 1px; border-radius: 10px; border:1px solid #22304f; background:#0b1220; color:#e5e7eb; margin-top:10px; direction:rtl;}
        button { margin-top:12px; width:100%; padding: 10px 12px; border-radius: 10px; border:1px solid #2b3b63; background:#0b1220; color:#e5e7eb; cursor:pointer; direction:rtl;}
        button:hover { background: #0e1933; }
        .err { color:#fecaca; margin-top; 10px; font-size; 13px; direction:rtl;}
        .hint { color:#9ca3af; font-size: 13px; direction:rtl;}
    </style>
</head>
<body>
    <div class="card">
        <div class="title">رمز عبور را وارد کنید</div>
        <div class="hint">فقط افراد مجاز.</div>
        <form method="post">
            <input type="password" name="pin" autofocus placeholder="رمز عبور">
            <button type="submit">ورود</button>
        </form>
        {% if error %}<div class="err">رمز عبور نادرست است</div>{% endif %}
    </div>
</body>
</html>
"""

DASHBOARD_HTML = """
<!doctype html>
<html>
<head>
    <meta charset="utf-8">
    <title>کنترل دروازه</title>
    <style>
        body { font-family: Arial, sans-serif; background:#0b1220; color:#e5e7eb; margin:0; direction:rtl; }
        .wrap { max-width: 900px; margin: 0 auto; padding: 24px; direction:rtl; }
        .card { background:#111a2e; border:1px solid #22304f; border-radius: 14px; padding: 18px; box-shadow: 0 6px 24px rgba(0,0,0,.25); direction:rtl; }
        .topbar { background:flex; justify-content:space-between; align-items:center; margin-bottom: 14px; direction:rtl; }
        a { color:#94c5fd; text-decoration:none; direction:rtl; }
        a:hover { text-decoration:underline; }
        .hint { color: #9ca3af; font-size: 13px; margin-top: 6px; direction:rtl; }
        ul { list-style:none; padding:0; margin: 14px 0 0 0; direction:rtl; }
        li { display:flex; justify-content:space-between; align-items:center; padding: 10px 12px; border:1px solid #22304f; 
            border-radius: 10px; margin-bottom: 10px; background:#0d162a; direction:rtl; }
        .plate { font-weight: 700; letter-spacing: .5px; direction:rtl; }
        .btn { display:inline-block; padding: 8px 10px; border-radius: 10px; border:1px solid #2b3b63; background:#0b1220; color:#e5e7eb; cursor:pointer; direction:rtl; }
        .btn:hover { background:#0e1933}
        .btn-danger { border-color:#7f1d1d; background:#1b0f12; color:#fecaca; }
        .btn-danger:hover { background:#2a1317; }
        .row { display:flex; gap: 10px; margin-top: 14px; }
        input { flex:1; padding: 10px 12px; border-radius: 10px; border:1px solid #22304f; background:#0b1220; color:#e5e7eb; direction:rtl; }
        .footer { margin-top: 14px; font-size: 12px; color:#9ca3af; direction:rtl; }
    </style>
</head>
<body>
    <div class="wrap">
        <div class="card">
            <div class="topbar">
                <div>
                    <div class="title">پلاک های مجاز عبور</div>
                    <div class="hint">پلاک های مجاز را اینجا اضافه یا حذف کنید</div>
                </div>
                <div>
                    <a class="btn" href="/logs">تاریخچه ثبت</a>
                    <a class="btn" href="/export.xlsx">دریافت فایل اکسل</a>
                    <a class="btn" href="/logout">خروج از حساب</a>
                </div>
            </div>

            <form class="row" method="post" action="/add">
                <input name="plate" placeholder="پلاک اینجا نوشته شود" required>
                <button class="btn" type="submit">افزودن</button>
            </form>

            <ul>
                {% for p in plates %}
                    <li>
                        <span class="plate">{{p}}</span>
                        <a class="btn btn-danger" href="/remove/{{p}}">حذف</a>
                    </li>
                {% endfor %}
            </ul>

            <div class="footer">دَرِ ورودی برای پلاک‌های بالا، به‌صورت خودکار باز میشود.</div>
        </div>
    </div>
</body>
</html>
"""

# -------------------------
# Helpers
# -------------------------
def load_config():
    if not os.path.exists(CONFIG_FILE):
        # safe default if config missing
        return {"admin_pin": "0000"}
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

CONFIG = load_config()
ADMIN_PIN = str(CONFIG.get("admin_pin", "0000"))

def load_plates():
    if not os.path.exists(PLATES_FILE):
        return []
    with open(PLATES_FILE, "r", encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]

def save_plates(plates):
    with open(PLATES_FILE, "w", encoding="utf-8") as f:
        for p in sorted(set(plates)):
            f.write(p + "\n")

def require_auth(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        if not session.get("authenticated"):
            return redirect("/login")
        return func(*args, **kwargs)
    return wrapper

# -------------------------
# Routes
# -------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        pin = request.form.get("pin", "")
        if pin == ADMIN_PIN:
            session["authenticated"] = True
            return redirect("/")
        return render_template_string(LOGIN_HTML, error=True)
    return render_template_string(LOGIN_HTML, error=False)

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")

@app.route("/")
@require_auth
def dashboard():
    return render_template_string(DASHBOARD_HTML, plates=load_plates())

@app.route("/add", methods=["POST"])
@require_auth
def add():
    plate = request.form["plate"].strip().upper()
    plates = load_plates()
    if plate and plate not in plates:
        plates.append(plate)
        save_plates(plates)
    return redirect("/")

@app.route("/remove/<plate>")
@require_auth
def remove(plate):
    plates = [p for p in load_plates() if p != plate]
    save_plates(plates)
    return redirect("/")

def iter_log_rows(max_rows=2000):
    # newest files first
    files = sorted(glob.glob(os.path.join(LOG_DIR, "plates_*.jsonl")), reverse=True)
    count = 0
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                        yield row
                        count += 1
                        if count >= max_rows:
                            return
                    except:
                        continue
        except:
            continue

@app.route("/logs")
@require_auth
def logs_page():
    rows = list(iter_log_rows(max_rows=200))
    # very basic HTML table
    html = "<h2>Recent Logs</h2><a href='/'>Back</a><table border=1 cellpadding=6>"
    html += "<tr><th>timestamp</th><th>event</th><th>plate</th><th>extra</th></tr>"
    for r in rows:
        html += f"<tr><td>{r.get('timestamp','')}</td><td>{r.get('event','')}</td><td>{r.get('plate','')}</td><td>{r.get('extra','')}</td></tr>"
    html += "</table>"
    return html

@app.route("/export.xlsx")
@require_auth
def export_xlsx():
    wb = Workbook()
    ws = wb.active
    ws.title = "Logs"

    headers = ["timestamp","event","plate","source","extra"]
    ws.append(headers)

    for r in iter_log_rows(max_rows=100000):    # will export a lot if needed
        extra = r.get("extra", "")
        # flatten common fields
        source = ""
        if isinstance(extra, dict):
            source = extra.get("source", "")
            extra = json.dumps(extra, ensure_ascii=False)
        ws.append([r.get("timestamp",""),r.get("event",""),r.get("plate",""), source, extra])

    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)

    return send_file(
        buf,
        as_attachment=True, 
        download_name="plate_logs.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


if __name__ == "__main__":
    # For LAN access= 0.0.0.0
    # For ONLY this PC access = 127.0.0.1
    app.run(host="0.0.0.0", port=5000)
