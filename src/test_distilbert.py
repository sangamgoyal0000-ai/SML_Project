from models import TruthLensModels

models = TruthLensModels()

text = "Scientists announced a new discovery in renewable energy."

result = models.distilbert.predict(text)

print("Prediction:", result["prediction"])
print("Scores:", result["scores"])