# Aspect Lens — private ABSA inference demo

## Setup on your laptop (Linux)
1. Save the selected checkpoint from the SemEval-2014 Colab notebook to Drive using the provided export cell. Download that folder to your laptop, unzip it if necessary, and rename/copy the folder to model/ inside this demo. The resulting structure must be:
   - model/model.pt
   - model/encoder_config/config.json
   - model/tokenizer/ (all tokenizer files)
   - model/metrics.json
2. Run from the directory containing app.py:

       python3 -m venv .venv
       source .venv/bin/activate
       pip install -r requirements.txt
       python -m unittest -v
       python verify_model.py model
       python -m streamlit run app.py --server.address 127.0.0.1

   If you use Windows, activate with .venv\Scripts\Activate.ps1 instead. On CPU, model loading may take a few seconds; the PyTorch install can be large. Compare package versions in metrics.json if numerical parity differs. Only use the checkpoint you trained yourself; never substitute unknown .pt files.

3. Open the localhost URL shown by Streamlit (usually http://localhost:8501). Enter a review and one or more explicit aspects. The interface compares the three sentiment scores for each target.

## Experiment
On the 1,120-example SemEval-2014 processed Restaurant benchmark, the preselected BERT-CLS scored 81.25% accuracy, 0.7018 macro-F1. The separately evaluated aspect-attention model scored 82.50% and 0.7256; CLS remained the preselected model because it had higher internal validation macro-F1. The report records both results. These are the user's actual Colab results, not results produced by this UI. Neutral recall was 36.22% for CLS; only 1 of 3 synthetic opposing-aspect pairs were both correct. Do not call the app production-ready.

The app re-creates the exact encoder/heads from saved local config and loads the state dictionary; no online model download or server-side storage of reviews. Source files are independent from the friend's notebook. Data: https://alt.qcri.org/semeval2014/task4/index.php?id=data-and-tools ; BERT: https://aclanthology.org/N19-1423/.

Private educational prototype: the original benchmark data has redistribution restrictions. Do not commit data, weights, vocabulary or metrics containing private text to a public repo. This archive contains source code only. Public deployment requires verifying rights to the data and trained model (or a permissively licensed alternative). For now, localhost is the first deployment stage. The app intentionally rejects unfamiliar checkpoint schemas rather than guessing labels.

## Verification
Unit tests test pure input/metadata helpers. verify_model.py checks the user's recorded Colab inference example (negative score approximately 0.9405). The live UI/checkpoint parity must be verified on the laptop with the actual saved weights. Model and tokenizer are not included.
