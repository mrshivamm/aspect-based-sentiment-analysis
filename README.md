# Aspect-Based Sentiment Analysis (ABSA)

An educational NLP project that predicts sentiment toward a **specified aspect** in a restaurant review, rather than assigning one sentiment to the entire sentence.

**Example (illustrative):**

| Review | Aspect | Expected polarity |
| --- | --- | --- |
| The pizza was excellent, but the service was slow. | pizza | Positive |
| The pizza was excellent, but the service was slow. | service | Negative |

The task is three-class aspect-term polarity classification (positive, neutral, negative). The aspect is supplied as input; the system does not automatically extract aspect terms.

## Technical approach

- Python, PyTorch, Hugging Face Transformers, scikit-learn and pandas.
- Sentence-grouped, stratified training/validation split to prevent closely related annotations of the same sentence from appearing in both partitions.
- Majority-class, sentence-only TF-IDF + logistic regression, and aspect-conditioned TF-IDF baselines.
- Fine-tuned BERT-base-uncased with sentence–aspect paired inputs and two alternative classifier heads:
  - **BERT CLS:** contextual CLS representation followed by a classification head.
  - **BERT + masked aspect attention:** pools aspect tokens, attends to valid review tokens, and combines the aspect, attended context and CLS representations.
- Class-weighted cross-entropy, AdamW, learning rate of 2e-5, batch size 16, maximum sequence length 128 and up to three epochs.
- Model selection based on internal validation macro-F1; the separate test set is used for evaluation, not selection.

## Data

The experiment uses a processed three-class version of the SemEval-2014 Task 4 Restaurant aspect-term sentiment dataset. It contains 3,608 training annotations before leakage filtering and 1,120 test annotations (not 1,120 distinct reviews). One overlapping normalized sentence group was removed from the training data. Conflict-polarity examples are not part of this three-class test.

Original task and dataset source: [SemEval-2014 Task 4](https://alt.qcri.org/semeval2014/task4/index.php?id=data-and-tools). The original benchmark has redistribution and noncommercial-use restrictions. Keep dataset files and trained checkpoints out of the public repository. Obtain the data through an authorized source and comply with its terms.

## Experimental results

Recorded results from one Colab evaluation run on the 1,120 held-out aspect annotations:

| Model | Test accuracy | Test macro-F1 |
| --- | ---: | ---: |
| Majority baseline | 65.00% | 0.2626 |
| Sentence-only TF-IDF | 72.05% | 0.5975 |
| Aspect-conditioned TF-IDF | 75.00% | 0.6348 |
| BERT CLS (validation-selected) | 81.25% | 0.7018 |
| BERT + masked aspect attention | 82.50% | 0.7256 |

BERT CLS was selected before the test evaluation because it had the higher internal validation macro-F1 (0.7337 versus 0.7244). The attention model's higher test score is a comparison, not a reason to reselect a model after reviewing the test data.

The selected model's neutral recall was 36.22%; only one of three illustrative paired-aspect diagnostics had both targets correctly classified. Accuracy alone does not show these weaknesses. Results are from one run on a restaurant-domain, three-class benchmark; they are not official four-class SemEval leaderboard scores.

## Reproduce the experiment

1. Open `ABSA_SemEval2014_Explained.ipynb` in Google Colab.
2. Select a GPU runtime (T4 is sufficient for the recorded experiment).
3. Run the environment and data-loading cells first, using authorized data access. The notebook includes instructions for local files.
4. Run the baseline, neural training, validation-selection, and held-out evaluation cells in order.
5. Save the selected model artifacts privately if local inference is needed.

The notebook explains the design choices, alternative algorithms, validation procedure, metrics, and model limitations.

## Local inference prototype (Aspect Lens)

The optional Streamlit source supports user-supplied review text and one or more explicit aspects. To run it, place the privately exported checkpoint under `model/` next to `app.py`:

- `model/model.pt`
- `model/encoder_config/config.json`
- `model/tokenizer/`
- `model/metrics.json`

From the app directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python verify_model.py model
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local URL shown in the terminal. The source includes a checkpoint-parity check; local execution with the real weights still needs to be verified. No public model deployment is claimed.

## Limitations and next steps

- Improve neutral-class recall and aspect-specific errors.
- Evaluate multiple random seeds and a separate, untouched mixed-sentiment challenge set.
- Compare masked attention with a simpler aspect-pooling ablation.
- Verify checkpoint parity and data/model permissions before any public deployment.

## References

- Pontiki et al., [SemEval-2014 Task 4: Aspect Based Sentiment Analysis](https://aclanthology.org/S14-2004/).
- Devlin et al., [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/).
