"""Check local reproduction against the actual Colab inference example."""
import sys
from inference import Predictor

p=Predictor(sys.argv[1] if len(sys.argv)>1 else 'model')
r=p.predict('The pizza was great, but service was slow.',['service'])[0]
print(r)
assert p.meta['selected_model']=='bert_cls','Expected the preselected BERT CLS model'
assert r['sentiment']=='negative','Prediction differs from recorded Colab result'
assert abs(r['scores']['negative']-0.9404973)<0.02,'Score differs; verify saved version and libraries'
print('Colab/local prediction parity passed.')
