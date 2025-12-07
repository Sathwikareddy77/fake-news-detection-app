from flask import Flask, render_template, request
import pickle


model = pickle.load(open("model/fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["news"]
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]

    result = "FAKE NEWS ❌" if prediction == 0 else "REAL NEWS ✅"

    return render_template("result.html", news=text, result=result)

if __name__ == "__main__":
    app.run(debug=True)
