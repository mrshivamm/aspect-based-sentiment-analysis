"""Offline inference using the exact Colab checkpoint architecture."""
from pathlib import Path
import math
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer
from helpers import LABELS, load_metadata, target_present

class SentimentBERT(nn.Module):
    def __init__(self,architecture,encoder_config):
        super().__init__()
        self.architecture=architecture
        # Initialize from local config, then restore every trained parameter.
        self.encoder=AutoModel.from_config(encoder_config)
        d=self.encoder.config.hidden_size
        self.dropout=nn.Dropout(0.2)
        if architecture=='bert_cls':
            self.classifier=nn.Linear(d,3)
        elif architecture=='bert_aspect_attention':
            self.query=nn.Linear(d,d,bias=False)
            self.key=nn.Linear(d,d,bias=False)
            self.classifier=nn.Linear(3*d,3)
        else:
            raise ValueError('Unknown checkpoint architecture')

    def forward(self,input_ids,attention_mask,token_type_ids,special_tokens_mask):
        h=self.encoder(input_ids=input_ids,attention_mask=attention_mask,
                       token_type_ids=token_type_ids).last_hidden_state
        cls=h[:,0,:]
        if self.architecture=='bert_cls':
            rep=cls
        else:
            ordinary=attention_mask.bool() & ~special_tokens_mask.bool()
            target_mask=ordinary & token_type_ids.eq(1)
            context_mask=ordinary & token_type_ids.eq(0)
            if not target_mask.any(1).all() or not context_mask.any(1).all():
                raise ValueError('Empty token segment; inspect inputs.')
            a=(h*target_mask.unsqueeze(-1)).sum(1)/target_mask.sum(1,keepdim=True)
            score=(self.key(h)*self.query(a).unsqueeze(1)).sum(-1)/math.sqrt(h.size(-1))
            score=score.masked_fill(~context_mask,torch.finfo(score.dtype).min)
            context=(h*torch.softmax(score,dim=1).unsqueeze(-1)).sum(1)
            rep=torch.cat([cls,a,context],dim=1)
        return self.classifier(self.dropout(rep))

class Predictor:
    def __init__(self,folder,device='cpu'):
        folder=Path(folder)
        self.meta=load_metadata(folder)
        self.device=torch.device(device)
        self.tokenizer=AutoTokenizer.from_pretrained(folder/'tokenizer',local_files_only=True,use_fast=True)
        cfg=AutoConfig.from_pretrained(folder/'encoder_config',local_files_only=True)
        self.model=SentimentBERT(self.meta['selected_model'],cfg)
        # Never load arbitrary user-uploaded pickle/model files. This is your own trusted checkpoint.
        self.model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True),strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self,review,aspects):
        if not review.strip() or len(review)>2000:
            raise ValueError('Review must be between 1 and 2000 characters.')
        if not aspects or len(aspects)>8:
            raise ValueError('Choose one to eight target aspects.')
        xs=self.tokenizer([review]*len(aspects),aspects,padding=True,truncation='only_first',
            max_length=self.meta['max_length'],return_special_tokens_mask=True,
            return_token_type_ids=True,return_tensors='pt')
        scores=self.model(**{k:v.to(self.device) for k,v in xs.items()}).softmax(-1).cpu().tolist()
        result=[]
        for a,p in zip(aspects,scores):
            result.append({'aspect':a,'sentiment':LABELS[max(range(3),key=lambda i:p[i])],
                       'scores':dict(zip(LABELS,p)), 'target_present':target_present(review,a)})
        return result
