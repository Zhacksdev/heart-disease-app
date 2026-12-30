# Heart disease classifiers

Two Streamlit apps that predict heart disease on the Cleveland dataset, one with a small neural network and one with a large language model. Both are tested on the same patients, so the results can be compared fairly.

> Made for a university course. The predictions are for learning and are not medical advice.

| Folder | Approach |
|---|---|
| [`dnn-app`](dnn-app/) | Neural network from scikit-learn with two hidden layers (32 and 16 units) |
| [`llm-app`](llm-app/) | Language model on Groq or Gemini that receives the patient's 13 features and explains its answer |

## Neural network results

Measured on 61 patients the model had not seen (20% of the data, seed 42):

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 83.6% | 80.0% | 85.7% | 82.8% |

The test set is small, so expect these numbers to move with a different split. The full figures are in [`dnn-app/artifacts/metrics.json`](dnn-app/artifacts/metrics.json).

## Run it locally

```bash
cd dnn-app
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

The language model app also needs an API key. Its [README](llm-app/README.md) explains the setup and the evaluation, in Indonesian.
