import os
import re
import sqlite3
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, send_file, flash
from PIL import Image
import pytesseract
import fitz  # PyMuPDF

app = Flask(__name__)
app.secret_key = "secret-key-for-demo"
app.config["UPLOAD_FOLDER"] = os.path.join("static", "uploads")

# CHANGE THIS PATH IF YOUR TESSERACT IS IN A DIFFERENT LOCATION
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# ====================== DB HELPERS ======================

def get_db_connection():
    conn = sqlite3.connect("forms.db")
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT,
            uploaded_at TEXT,
            full_text TEXT,
            applicant_name TEXT,
            dob TEXT,
            phone TEXT,
            email TEXT,
            address TEXT,
            application_id TEXT,
            subject TEXT,
            reason TEXT
        )
        """
    )
    conn.commit()
    conn.close()


# ====================== OCR HELPERS ======================

def ocr_image(path: str) -> str:
    """OCR for single image (jpg/png)."""
    img = Image.open(path)
    text = pytesseract.image_to_string(img, lang="eng")
    text = text.replace("\r", "")
    return text


def ocr_pdf(path: str) -> str:
    """
    PDF -> images using PyMuPDF (fitz) -> OCR via pytesseract.
    Does NOT need Poppler.
    """
    all_text = []
    doc = fitz.open(path)
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(alpha=False)  # RGB
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        text = pytesseract.image_to_string(img, lang="eng")
        all_text.append(text.replace("\r", ""))
    doc.close()
    return "\n\n".join(all_text)


# ================== EXTRACTION HELPERS ===================

def extract_email(text: str):
    m = re.search(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", text)
    return m.group(0) if m else ""


def extract_phone(text: str):
    # Indian-style mobile
    m = re.search(r"(?:\+91[-\s]?)?[6-9]\d{9}", text)
    return m.group(0) if m else ""


def extract_dob(text: str):
    # dd-mm-yyyy / dd/mm/yyyy / dd.mm.yyyy
    m = re.search(r"\b(\d{2}[\/\-.]\d{2}[\/\-.]\d{4})\b", text)
    if m:
        return m.group(1)
    return ""


def extract_application_id(text: str):
    # Example: APP2025001, APP-2025-001 etc.
    m = re.search(r"\bAPP[-_]?\d{3,}\b", text, re.IGNORECASE)
    return m.group(0) if m else ""


def extract_name_and_address(text: str):
    """Label-based extraction: Name: , Address:"""
    name = ""
    address = ""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    lower_lines = [l.lower() for l in lines]

    for line, low in zip(lines, lower_lines):
        if low.startswith("name"):
            parts = line.split(":", 1)
            name = parts[1].strip() if len(parts) > 1 else line[4:].strip()
        if low.startswith("address"):
            parts = line.split(":", 1)
            address = parts[1].strip() if len(parts) > 1 else line[7:].strip()

    return name, address


def extract_subject_and_reason(text: str):
    """Label-based extraction: Sub:, Subject:, Reason:"""
    subject = ""
    reason = ""

    lines = [l.strip() for l in text.splitlines() if l.strip()]
    lower_lines = [l.lower() for l in lines]

    for i, low in enumerate(lower_lines):
        # Direct labels: Sub: / Subject:
        if low.startswith("sub:") or low.startswith("subject:"):
            parts = lines[i].split(":", 1)
            if len(parts) > 1:
                subject = parts[1].strip()

        # If line contains word "reason"
        if "reason" in low:
            parts = lines[i].split(":", 1)
            if len(parts) > 1:
                reason = parts[1].strip()
            else:
                idx = low.find("reason")
                reason = lines[i][idx + len("reason"):].strip(" :.-")

    # Fallback: any line starting with "sub"
    if not subject:
        for line, low in zip(lines, lower_lines):
            if low.startswith("sub"):
                subject = line.split(":", 1)[-1].strip()
                break

    return subject, reason


def extract_from_paragraph_v2(text: str):
    """
    Heuristic extraction for fully paragraph-style text.
    Tries to find:
    - name: from patterns like 'I am Harshitha', 'I, Harshitha', 'This is Harshitha'
    - subject: rough summary line if 'meeting' / 'leave' / 'application' etc.
    - reason: anything after 'because', 'due to', 'for', etc. (weak!)
    - amount: first number that looks like money (we'll fold into subject)
    """
    name = ""
    subject = ""
    reason = ""
    amount = ""

    # Normalize
    clean_text = " ".join(text.split())
    lower = clean_text.lower()

    # 1) Name patterns
    # NOTE: works better if the name is capitalized in the OCR result (Harshitha, not harshitha)
    name_patterns = [
        r"\bi am ([A-Z][a-zA-Z]+)\b",
        r"\bi, ([A-Z][a-zA-Z]+)\b",
        r"\bthis is ([A-Z][a-zA-Z]+)\b",
        r"\bmy name is ([A-Z][a-zA-Z]+)\b",
    ]
    for pat in name_patterns:
        m = re.search(pat, clean_text)
        if m:
            name = m.group(1).strip()
            break

    # 2) Amount (e.g., 5000 / ₹5000 / Rs. 5000)
    m_amt = re.search(r"(?:rs\.?\s*|₹\s*)?(\d{3,})", clean_text, re.IGNORECASE)
    if m_amt:
        amount = m_amt.group(1)

    # 3) Subject: look for "meeting", "leave", "application", "reimbursement", etc.
    keywords = ["meeting", "leave", "application", "reimbursement", "amount", "payment"]
    for kw in keywords:
        if kw in lower:
            idx = lower.find(kw)
            start = max(0, idx - 30)
            end = min(len(clean_text), idx + 50)
            subject = clean_text[start:end].strip(" .,:;-")
            break

    # 4) Reason: after words like "because", "due to", "for", "as"
    reason_triggers = ["because", "due to", "for", "as"]
    for trig in reason_triggers:
        if trig in lower:
            idx = lower.find(trig)
            reason = clean_text[idx + len(trig):].strip(" .,:;-")
            break

    return name, subject, reason, amount


# ========================= ROUTES ========================

@app.route("/")
def home():
    return redirect(url_for("upload_page"))


@app.route("/upload")
def upload_page():
    return render_template("index.html", full_text=None, fields={}, image_file=None)


@app.route("/extract", methods=["POST"])
def extract():
    if "file" not in request.files:
        flash("No file part")
        return redirect(url_for("upload_page"))

    file = request.files["file"]
    if file.filename == "":
        flash("No selected file")
        return redirect(url_for("upload_page"))

    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    filename = datetime.now().strftime("%Y%m%d_%H%M%S_") + file.filename
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    # Decide based on extension: image vs PDF
    ext = os.path.splitext(file.filename)[1].lower()
    if ext in [".png", ".jpg", ".jpeg"]:
        full_text = ocr_image(save_path)
    elif ext == ".pdf":
        try:
            full_text = ocr_pdf(save_path)
        except Exception as e:
            flash(f"PDF OCR error: {e}")
            return redirect(url_for("upload_page"))
    else:
        flash("Please upload PNG/JPG/PDF only.")
        return redirect(url_for("upload_page"))

    # -------- extraction --------
    email = extract_email(full_text)
    phone = extract_phone(full_text)
    dob = extract_dob(full_text)
    app_id = extract_application_id(full_text)
    name, address = extract_name_and_address(full_text)
    subject, reason = extract_subject_and_reason(full_text)

    # Small cleanup
    subject = subject.replace(" por ", " for ")

    # -------- Paragraph-style fallback (NEW) --------
    p_name, p_subject, p_reason, p_amount = extract_from_paragraph_v2(full_text)

    if not name and p_name:
        name = p_name
    if not subject and p_subject:
        subject = p_subject
    if not reason and p_reason:
        reason = p_reason

    # Fold amount into subject if useful
    if p_amount:
        if not subject:
            subject = f"Amount related request ({p_amount})"
        elif p_amount not in subject:
            subject = subject + f" (amount {p_amount})"

    fields = {
        "applicant_name": name,
        "dob": dob,
        "phone": phone,
        "email": email,
        "address": address,
        "application_id": app_id,
        "subject": subject,
        "reason": reason,
    }

    return render_template(
        "index.html",
        image_file=filename if ext != ".pdf" else None,
        full_text=full_text,
        fields=fields,
    )


@app.route("/save", methods=["POST"])
def save():
    data = request.form
    file_name = data.get("file_name", "")
    full_text = data.get("full_text", "")

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO applications
        (file_name, uploaded_at, full_text, applicant_name, dob, phone, email,
         address, application_id, subject, reason)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            file_name,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            full_text,
            data.get("applicant_name", ""),
            data.get("dob", ""),
            data.get("phone", ""),
            data.get("email", ""),
            data.get("address", ""),
            data.get("application_id", ""),
            data.get("subject", ""),
            data.get("reason", ""),
        ),
    )
    conn.commit()
    conn.close()
    flash("Record saved successfully!")
    return redirect(url_for("list_docs"))


@app.route("/docs")
def list_docs():
    conn = get_db_connection()
    rows = conn.execute("SELECT * FROM applications ORDER BY id DESC").fetchall()
    conn.close()
    return render_template("list.html", rows=rows)


@app.route("/docs/<int:doc_id>")
def view_doc(doc_id):
    conn = get_db_connection()
    row = conn.execute("SELECT * FROM applications WHERE id = ?", (doc_id,)).fetchone()
    conn.close()
    if not row:
        flash("Document not found")
        return redirect(url_for("list_docs"))
    return render_template("result.html", row=row)


@app.route("/download_txt/<int:doc_id>")
def download_txt(doc_id):
    conn = get_db_connection()
    row = conn.execute("SELECT * FROM applications WHERE id = ?", (doc_id,)).fetchone()
    conn.close()
    if not row:
        flash("Document not found")
        return redirect(url_for("list_docs"))

    content = row["full_text"] or ""
    filename = f"application_{doc_id}.txt"
    path = os.path.join("static", filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

    return send_file(path, as_attachment=True, download_name=filename)


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
