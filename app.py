from flask import Flask, render_template, request
import os
import PyPDF2
import docx2txt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ensure uploads folder exists
os.makedirs("uploads", exist_ok=True)

# -------- Extract Text --------
def extract_text(filepath):
    text = ""

    if filepath.endswith('.pdf'):
        with open(filepath, "rb") as f:
            pdf = PyPDF2.PdfReader(f)
            for page in pdf.pages:
                if page.extract_text():
                    text += page.extract_text()

    elif filepath.endswith('.docx'):
        text = docx2txt.process(filepath)

    return text.lower()

# -------- ATS Score --------
def calculate_score(resume, jd):
    cv = CountVectorizer()
    matrix = cv.fit_transform([resume, jd])
    score = cosine_similarity(matrix)[0][1]
    return round(score * 100, 2)

# -------- Route --------
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['resume']
        jd = request.form['jd']

        if file.filename == "":
            return "No file uploaded"

        # remove spaces from filename
        filename = file.filename.replace(" ", "_")

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

        # save file
        file.save(filepath)

        # extract text
        resume_text = extract_text(filepath)

        if resume_text.strip() == "":
            return "Error reading file!"

        # calculate score
        score = calculate_score(resume_text, jd.lower())

        return render_template('result.html', score=score)

    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)