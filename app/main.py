"""Flask app skeleton. Step 1: just a home page that loads.

Prediction (upload a photo, get a label) comes in step 2.
Run with: python app/main.py
"""

from pathlib import Path

from flask import Flask, render_template

app = Flask(__name__,
            template_folder=str(Path(__file__).resolve().parent.parent / "templates"),
            static_folder=str(Path(__file__).resolve().parent.parent / "static"))


@app.route("/")
def home():
    return render_template("index.html")


if __name__ == "__main__":
    # debug on for now, will turn it off before any real deploy
    app.run(host="127.0.0.1", port=5000, debug=True)
