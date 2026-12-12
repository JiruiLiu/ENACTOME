"""Apply Oxford spelling to prose and figure labels while preserving code, links and
official names.
"""
import re
STEMS=('general','parameter','optim','organ','reorgan','local','normal','standard','stabil','initial','reinitial','regular','random','synchron','discret','quant','character','summar','penal','real','recogn','minim','maxim','emphas','special','visual','priorit','categor','central','decentral','parallel','vector','final','util','formal')
SUFFIXES=('e','es','ed','ing','ation','ations','able','ability','abilities','er','ers')
MAPPING={stem+'is'+suffix:stem+'iz'+suffix for stem in STEMS for suffix in SUFFIXES}
MAPPING.update({'behavior':'behaviour','behaviors':'behaviours','behavioral':'behavioural','color':'colour','colors':'colours','colored':'coloured','gray':'grey','center':'centre','centered':'centred','centers':'centres','centering':'centring','neighbor':'neighbour','neighbors':'neighbours','neighborhood':'neighbourhood','neighborhoods':'neighbourhoods','analyze':'analyse','analyzed':'analysed','analyzing':'analysing','modeling':'modelling','modeled':'modelled','labeled':'labelled','labeling':'labelling'})
PROTECTED=('Brain Modeling ToolKit',)
TOKEN=re.compile(r'\b[A-Za-z]+\b')
# Protect code spans, URL/link destinations and fixed official names.
PROTECT=re.compile(r'`[^`]*`|https?://[^\s<>]+|(?<=\]\()[^)]*(?=\))|'+ '|'.join(re.escape(p) for p in PROTECTED))
def oxford_text(text):
 def transform(s):
  def word(m):
   w=m[0];new=MAPPING.get(w.lower(),w)
   if w.isupper():return new.upper()
   return new[0].upper()+new[1:] if w[0].isupper() else new
  return TOKEN.sub(word,s)
 out=[];start=0
 for m in PROTECT.finditer(text):out.extend([transform(text[start:m.start()]),m[0]]);start=m.end()
 out.append(transform(text[start:]));return ''.join(out)
