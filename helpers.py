"""Pure input and metadata validation shared by UI and CLI."""
import json
import re
import unicodedata
from pathlib import Path

LABELS = ['negative', 'neutral', 'positive']
ARCHITECTURES = ('bert_cls','bert_aspect_attention')

def normalize(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())

def parse_aspects(text):
    values = list(dict.fromkeys(x.strip() for x in re.split(r'[,\n]',text) if x.strip()))
    if not values or len(values)>8 or any(len(x)>160 for x in values):
        raise ValueError('Enter one to eight aspects (at most 160 characters each).')
    return values

def target_present(review, target):
    return bool(re.search(r'(?<!\w)'+re.escape(normalize(target))+r'(?!\w)',normalize(review)))

def load_metadata(folder):
    p = Path(folder)
    required = [p/'model.pt',p/'encoder_config'/'config.json',p/'tokenizer'/'tokenizer_config.json',p/'metrics.json']
    missing = [str(x.relative_to(p)) for x in required if not x.is_file()]
    if missing:
        raise FileNotFoundError('Missing artifact(s): '+', '.join(missing))
    meta = json.loads((p/'metrics.json').read_text())
    if meta.get('labels') != LABELS or meta.get('selected_model') not in ARCHITECTURES:
        raise ValueError('Expected a selected neural SemEval-2014 checkpoint and the exact 3-label order.')
    if not isinstance(meta.get('max_length'),int) or not 8<=meta['max_length']<=512:
        raise ValueError('Invalid tokenizer maximum length.')
    return meta
