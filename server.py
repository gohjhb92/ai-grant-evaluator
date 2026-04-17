"""Flask backend for AI Grant Evaluator web app."""

from flask import Flask, jsonify, render_template, request

from evaluator import evaluate_application

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB max upload


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/evaluate", methods=["POST"])
def evaluate():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "No file selected"}), 400

    file_bytes = f.read()
    file_type = "pdf" if f.filename.lower().endswith(".pdf") else "text"

    try:
        report = evaluate_application(file_bytes, file_type)
        return jsonify(report.model_dump())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=False, port=5000)
