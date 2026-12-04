"""Genera notebook 02; --check-data ejecuta sus celdas reales de preparación local."""
import ast
import json
import sys
from pathlib import Path
from textwrap import dedent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
cells = []
def md(s):
    cells.append(dict(cell_type='markdown', id=f'md-{len(cells)}', metadata={}, source=dedent(s).strip()+'\n'))
def code(s, name):
    s=dedent(s).strip()+'\n'
    if not s.startswith('%'): ast.parse(s)
    cells.append(dict(cell_type='code',id=name,metadata={},source=s,execution_count=None,outputs=[]))

md('''
# Suficiencia 02 — tres plantillas y verificación de afirmaciones

Compara retrieval, question answering y fact checking en **dos tareas separadas**.
A: mismas preguntas/fragmentos del notebook 01 (fact checking sobre preguntas es exploratorio).
B: afirmación original/fragmento; gold humano es evidencia asociada, **no necesariamente decisiva**.
C: cobertura del conjunto frente a NEI, con preguntas humanas y pool artificial: diagnóstico offline,
no simulación de búsqueda web ni autorización de parada en producción.

Google describe fact checking como recuperación de evidencia que apoya **o refuta** afirmaciones:
https://huggingface.co/google/embeddinggemma-300m#prompt-instructions
Una similitud alta no da un veredicto. No se entrena un adaptador.
Dev ya fue examinado en v1: esta comparación es exploratoria; confirmar luego en datos nuevos.
''')
code('%pip install -q -U sentence-transformers transformers accelerate scikit-learn pandas huggingface_hub', 'install')
code('''
from pathlib import Path
from datetime import datetime, timezone
from google.colab import drive, userdata
drive.mount('/content/drive')
DATA_DIR = Path('/content/drive/MyDrive/ltv-LoRa-adapters/databases/suf')
RUN_DIR = Path('/content/drive/MyDrive/ltv-LoRa-adapters/outputs/suficiencia_fact_checking') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
RUN_DIR.mkdir(parents=True, exist_ok=False)
hf_token = userdata.get('HF_TOKEN')
assert hf_token, 'Configura HF_TOKEN y acepta la licencia de EmbeddingGemma.'
''','setup')
md('''
## Datos y protocolo fijado antes de medir

Reutiliza los cuatro JSONL v1: no hay que subir nuevos datos crudos. Los negativos de B son
fragmentos de otros claims del mismo split: uno aleatorio y otro de claim cercano por palabras.
Son **negativos supuestos**, no anotaciones humanas; pueden aportar evidencia accidentalmente.
El texto duplicado entre claims se excluye de esos negativos cuando coincide con un positivo.
Los umbrales se derivan en train. No usar dev para elegir la plantilla y afirmar confirmación final.
''')
code('''
import json, hashlib, random, re
from collections import defaultdict, Counter

FILES = {'train':'validacion_suficiencia_train_v1.jsonl',
         'dev':'validacion_suficiencia_dev_v1.jsonl',
         'questions':'verdad_subpreguntas_v1.jsonl', 'claims':'verdad_claims_v1.jsonl'}
def read_rows(name):
    with (DATA_DIR / FILES[name]).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]
raw = {name:read_rows(name) for name in FILES}
input_hashes = {name:hashlib.sha256((DATA_DIR/file).read_bytes()).hexdigest() for name,file in FILES.items()}
claims = {r['claim_id']:r for r in raw['claims']}
assert len(claims)==len(raw['claims'])
assert set(r['claim_id'] for r in raw['train']).isdisjoint(r['claim_id'] for r in raw['dev'])
for split in ['train','dev']:
    assert all(r['split']==split and claims[r['claim_id']]['split']==split for r in raw[split])
assert sum(r['all_unanswerable'] for r in raw['questions'])==410
assert sum(r['is_not_enough_evidence'] for r in raw['claims'])==317

def tokens(text):
    return set(re.findall(r'[a-z0-9]{3,}', text.lower()))
def build_claim_pairs(split):
    rng=random.Random(42)
    positives=defaultdict(dict)
    for r in raw[split]:
        if r['etiqueta']==1: positives[r['claim_id']][r['snippet']]=r
    ids=sorted(positives)
    words={cid:tokens(claims[cid]['claim']) for cid in ids}
    index=defaultdict(set)
    for cid in ids:
        for word in words[cid]: index[word].add(cid)
    rows=[]
    for cid in ids:
        neighbors=Counter(other for word in words[cid] for other in index[word] if other!=cid)
        ordered=sorted(neighbors, key=lambda other:(-neighbors[other]/max(1,len(words[cid]|words[other])),other))
        near=next((other for other in ordered if any(s not in positives[cid] for s in positives[other])),None)
        eligible=[other for other in ids if other!=cid and any(s not in positives[cid] for s in positives[other])]
        assert eligible
        for i,snippet in enumerate(positives[cid]):
            base=dict(claim_id=cid,split=split,claim=claims[cid]['claim'],claim_label=claims[cid]['label'])
            rows.append(dict(base,pair_id=f'{cid}_p{i}',snippet=snippet,etiqueta=1,
                             tipo_de_negativo='positive_associated',source_claim_id=cid))
            for kind,other in [('easy_cross_claim',rng.choice(eligible)),('hard_lexical_cross_claim',near)]:
                if other is None: continue
                candidates=sorted(s for s in positives[other] if s not in positives[cid])
                rows.append(dict(base,pair_id=f'{cid}_p{i}_{kind}',snippet=rng.choice(candidates),
                                 etiqueta=0,tipo_de_negativo=kind,source_claim_id=other))
    # Repeated negatives add no independent information.
    unique={(r['claim_id'],r['snippet'],r['tipo_de_negativo']):r for r in rows}
    return list(unique.values())
claim_pairs={split:build_claim_pairs(split) for split in ['train','dev']}
for split,rows in claim_pairs.items():
    assert all(claims[r['source_claim_id']]['split']==split for r in rows)
    print(split, 'pregunta-pares',len(raw[split]),'claim-pares',len(rows))
    with (RUN_DIR/f'claim_pairs_{split}.jsonl').open('w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\\n')
print('Datos verificados. No hay nuevos gold de evidencia decisiva.')
''','data')
md('''
## Modelo, prefijos y auditoría de truncamiento

Se fija la revisión de Hugging Face al iniciar la corrida y se guarda en el informe.
Los prefijos se añaden exactamente una vez. Se guarda cada bloque de scores al terminar.
Usa GPU; reduce BATCH_SIZE si falta memoria. No se cargan modelos NLI en esta comparación.
''')
code('''
import numpy as np
import pandas as pd
import torch
import importlib.metadata as metadata
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer
MODEL_ID='google/embeddinggemma-300m'
REVISION=HfApi().model_info(MODEL_ID,token=hf_token).sha
PREFIXES={'retrieval':'task: search result | query: ',
          'qa':'task: question answering | query: ',
          'fact':'task: fact checking | query: '}
DOC_PREFIX='title: none | text: '
BATCH_SIZE=32
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
model=SentenceTransformer(MODEL_ID,revision=REVISION,token=hf_token,device=DEVICE,
                         model_kwargs={'torch_dtype':torch.float32})
model.eval()
truncation=[]
cache={}
def vectors(texts,prefix):
    values=list(dict.fromkeys(map(str,texts)))
    missing=[t for t in values if (prefix,t) not in cache]
    if missing:
        formatted=[prefix+t for t in missing]
        lengths=[]
        for i in range(0,len(formatted),256):
            lengths.extend(map(len,model.tokenizer(formatted[i:i+256],truncation=False)['input_ids']))
        truncation.append(dict(prefix=prefix,n=len(missing),over_limit=sum(n>model.max_seq_length for n in lengths),max_tokens=max(lengths)))
        emb=model.encode(formatted,prompt='',batch_size=BATCH_SIZE,normalize_embeddings=True,
                         convert_to_numpy=True,show_progress_bar=True)
        assert np.isfinite(emb).all()
        cache.update({(prefix,t):e for t,e in zip(missing,emb)})
    return np.stack([cache[(prefix,str(t))] for t in texts])

def score(rows,query_field,tag):
    df=pd.DataFrame(rows)
    docs=vectors(df['snippet'].tolist(),DOC_PREFIX)
    for name,prefix in PREFIXES.items():
        queries=vectors(df[query_field].tolist(),prefix)
        df[name]=np.einsum('ij,ij->i',queries,docs)
        assert np.isfinite(df[name]).all()
    df.to_csv(RUN_DIR/f'scores_{tag}.csv.gz',index=False)
    return df
A={s:score(raw[s],'sub_pregunta',f'A_{s}') for s in ['train','dev']}
B={s:score(claim_pairs[s],'claim',f'B_{s}') for s in ['train','dev']}
print(pd.DataFrame(truncation))
''','model-scores')
md('''
## Comparación justa: estratos, umbrales y diferencias pareadas

AUC mide ordenamiento, no porcentaje de aciertos. Se reporta average precision como AP,
exactitud balanceada, sensibilidad, especificidad y falsos positivos. La distribución y correlación
permiten examinar redundancia. Bootstrap por claim; IC95 exploratorios, sin corrección por múltiples
comparaciones. B trata como positivo evidencia asociada, no etiqueta de apoyo/refutación.
''')
code('''
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve,confusion_matrix
def threshold(y,s):
    fpr,tpr,t=roc_curve(y,s)
    finite=np.isfinite(t)
    t=t[finite]; j=(tpr-fpr)[finite]
    return float(t[np.argmax(j)])
def metrics(y,s,t):
    y=np.asarray(y,dtype=int); s=np.asarray(s)
    tn,fp,fn,tp=confusion_matrix(y,s>=t,labels=[0,1]).ravel()
    return dict(n=len(y),auc=float(roc_auc_score(y,s)) if len(set(y))==2 else None,
                ap=float(average_precision_score(y,s)) if y.sum() else None,
                threshold=t,balanced_accuracy=float((tp/max(1,tp+fn)+tn/max(1,tn+fp))/2),
                recall=float(tp/max(1,tp+fn)),specificity=float(tn/max(1,tn+fp)),
                precision=float(tp/max(1,tp+fp)),tp=int(tp),tn=int(tn),fp=int(fp),fn=int(fn))
def bootstrap(df,left,right,n=1000):
    df=df.reset_index(drop=True)
    groups=list(df.groupby('claim_id').indices.values())
    rng=np.random.default_rng(42); diffs=[]
    y=df.etiqueta.to_numpy(); l=df[left].to_numpy(); r=df[right].to_numpy()
    for _ in range(n):
        idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
        if len(set(y[idx]))==2: diffs.append(roc_auc_score(y[idx],l[idx])-roc_auc_score(y[idx],r[idx]))
    return dict(delta=float(roc_auc_score(y,l)-roc_auc_score(y,r)),
                ci95=np.quantile(diffs,[.025,.975]).tolist(),n_boot=len(diffs),n_claims=len(groups))
report={'model':MODEL_ID,'revision':REVISION,'prefixes':PREFIXES,'input_hashes':input_hashes,
        'versions':{p:metadata.version(p) for p in ['sentence-transformers','transformers','torch','scikit-learn']},
        'limitations':['dev reused: exploratory','human answers, not raw web','synthetic negatives','no production stopping validation']}
taus={}
for task,frames in [('A',A),('B',B)]:
    taus[task]={name:threshold(frames['train'].etiqueta,frames['train'][name]) for name in PREFIXES}
    dev=frames['dev']; table=[]
    for kind in ['all']+sorted(dev.loc[dev.etiqueta==0,'tipo_de_negativo'].unique()):
        subset=dev if kind=='all' else dev[(dev.etiqueta==1)|(dev.tipo_de_negativo==kind)]
        for name in PREFIXES:
            table.append(dict(stratum=kind,prompt=name,**metrics(subset.etiqueta,subset[name],taus[task][name])))
    hard=dev[(dev.etiqueta==1)|dev.tipo_de_negativo.fillna('').str.contains('dificil|hard',regex=True)]
    report[task]={'metrics':table,'hard_bootstrap':{f'{left}_minus_{right}':bootstrap(hard,left,right)
                   for left,right in [('fact','qa'),('fact','retrieval'),('qa','retrieval')]},
                 'spearman_scores':dev[list(PREFIXES)].corr(method='spearman').to_dict(),
                 'distribution':{str(y):g[list(PREFIXES)].describe().to_dict() for y,g in dev.groupby('etiqueta')}}
    display(pd.DataFrame(table)); print(report[task]['hard_bootstrap'])
    (RUN_DIR/'resultados_parciales.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
''','metrics')
md('''
## Conjunto por claim: diagnóstico de cobertura y NEI

Para cada pregunta humana se consulta el mismo pool del claim (positivos asociados y distractores
de B), sin filtrar por etiqueta al puntuar. Se toma el máximo por pregunta; el umbral de A define
respondibilidad y la fracción cubierta define cobertura. Todos los claims y preguntas se conservan,
incluidos los sin candidato (cobertura 0). El umbral de cobertura se fija en train frente a no-NEI.
También se prueba el máximo fact-checking sobre el claim como señal simple y el oráculo humano.
Reportamos falsas paradas entre NEI, pero este pool construido con gold no es producción.
''')
code('''
Q=pd.DataFrame(raw['questions']); C=pd.DataFrame(raw['claims'])
coverage_frames={}; question_metrics=[]
for split in ['train','dev']:
    pool=defaultdict(set)
    for row in claim_pairs[split]: pool[row['claim_id']].add(row['snippet'])
    qrows=[]
    for row in raw['questions']:
        if row['split']!=split: continue
        snippets=sorted(pool[row['claim_id']]); out=dict(row)
        docs=vectors(snippets,DOC_PREFIX) if snippets else None
        for name,prefix in PREFIXES.items():
            query=vectors([row['question']],prefix)[0]
            out[name]=float(np.max(docs@query)) if snippets else -1.0
            out[name+'_covered']=int(bool(snippets) and out[name]>=taus['A'][name])
        qrows.append(out)
    qdf=pd.DataFrame(qrows)
    qdf.to_csv(RUN_DIR/f'question_coverage_{split}.csv.gz',index=False)
    frame=C[C.split==split].copy()
    frame['etiqueta']=1-frame.is_not_enough_evidence.astype(int)
    for name in PREFIXES:
        by=qdf.groupby('claim_id')[name+'_covered'].mean()
        frame[name]=frame.claim_id.map(by).fillna(0)
        if split=='dev': question_metrics.append(dict(prompt=name,**metrics(qdf.answerable,qdf[name],taus['A'][name])))
    frame['oracle']=frame.n_answerable_questions/frame.n_questions.clip(lower=1)
    frame['fact_claim_max']=frame.claim_id.map(B[split].groupby('claim_id')['fact'].max()).fillna(-1)
    coverage_frames[split]=frame
claim_metrics=[]
for name in list(PREFIXES)+['oracle','fact_claim_max']:
    tr=coverage_frames['train']; dv=coverage_frames['dev']
    t=threshold(tr.etiqueta,tr[name])
    claim_metrics.append(dict(method=name,**metrics(dv.etiqueta,dv[name],t)))
    dv[name+'_stop']=dv[name]>=t
    false_stop=dv[(dv.etiqueta==0)&dv[name+'_stop']]
    false_stop.to_csv(RUN_DIR/f'false_stops_{name}.csv',index=False)
    if name in PREFIXES:
        claim_metrics.append(dict(method=name+'_all_questions',**metrics(dv.etiqueta,dv[name],1.0)))
report['C']={'claim_metrics':claim_metrics,'question_metrics':question_metrics,
             'warning':'Offline gold-question pool; no autonomous search or production stop demonstrated'}
display(pd.DataFrame(claim_metrics)); display(pd.DataFrame(question_metrics))
''','coverage')
md('''
## Auditoría de evidencia decisiva: revisión humana obligatoria

Se crea una muestra equilibrada por estrato, con puntuaciones ocultas en el archivo a anotar.
Marcar `evidence_role`: supports / refutes / relevant_not_decisive / irrelevant / unclear.
Marcar `decisive_for_claim`: 1 si ese fragmento basta por sí mismo para decidir, 0 si no, vacío
si no puede juzgarse. Revisar en inglés el texto original; no deducir la etiqueta del claim.
La muestra es para diagnóstico, no una estimación representativa de todo dev. Idealmente dos
anotadores independientes y resolución de desacuerdos. Las respuestas humanas pueden omitir contexto.
''')
code('''
sample=B['dev'].groupby('tipo_de_negativo',group_keys=False).sample(frac=1,random_state=42)
sample=sample.groupby('tipo_de_negativo',group_keys=False).head(30)
audit=sample[['pair_id','claim_id','claim','snippet']].copy()
audit['evidence_role']=''; audit['decisive_for_claim']=''; audit['notes']=''
audit.to_csv(RUN_DIR/'auditoria_para_anotar.csv',index=False)
sample.to_csv(RUN_DIR/'auditoria_scores_separados.csv',index=False)
# Opcional: subir el CSV completado con este nombre a databases/suf.
ANNOTATED=DATA_DIR/'fact_checking_auditoria_anotada.csv'
report['manual']={'status':'pending','metrics':[]}
if ANNOTATED.exists():
    annotations=pd.read_csv(ANNOTATED,dtype={'pair_id':str})
    assert not annotations.pair_id.duplicated().any()
    assert set(annotations.pair_id)<=set(B['dev'].pair_id), 'IDs ajenos a esta versión'
    valid_roles={'supports','refutes','relevant_not_decisive','irrelevant','unclear'}
    assert set(annotations.evidence_role.dropna())<=valid_roles
    labels=pd.to_numeric(annotations.decisive_for_claim,errors='raise')
    assert set(labels.dropna())<={0,1}
    annotations['decisive_for_claim']=labels
    joined=B['dev'].merge(annotations[['pair_id','evidence_role','decisive_for_claim']],on='pair_id',validate='one_to_one')
    judged=joined.dropna(subset=['decisive_for_claim'])
    report['manual']['n_judged']=len(judged)
    report['manual']['roles']=joined.evidence_role.value_counts().to_dict()
    if judged.decisive_for_claim.nunique()==2:
        report['manual']['status']='exploratory_scored'
        report['manual']['metrics']=[dict(prompt=name,**metrics(judged.decisive_for_claim,judged[name],taus['B'][name])) for name in PREFIXES]
    else: print('Se necesitan ambas clases manuales para medir discriminación.')
else: print('Evidencia decisiva: pendiente de anotación. No se infiere de etiquetas sintéticas.')
report['truncation']=truncation
report['thresholds_train']=taus
(RUN_DIR/'resultado_fact_checking_v2.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print('Resultados y auditoría guardados en:',RUN_DIR)
''','audit-save')
md('''
## Cómo leer el resultado

1. A: ¿fact checking supera QA y retrieval con preguntas, especialmente en difíciles?
2. B: ¿mejora recuperar evidencia asociada a afirmaciones, también en distractores cercanos?
3. C: ¿disminuyen falsas paradas NEI sin perder muchos casos resolubles? Comparar con oráculo.
4. Auditoría: ¿la señal identifica evidencia decisiva o solo temática? Pendiente hasta anotar.

Un IC positivo no basta: revisar magnitud, errores y truncamiento. Una mejora en B no demuestra
suficiencia. Confirmar en snippets web reales, datos independientes y búsqueda completa antes de
decidir producción. No convertir similitud en probabilidad de verdad ni descartar refutaciones.
''')

output=HERE/'02_validacion_fact_checking.ipynb'
nb=dict(cells=cells,metadata={'accelerator':'GPU','kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},nbformat=4,nbformat_minor=5)
output.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
print(output)
if '--check-data' in sys.argv:
    target=ROOT/'data/processed/suf/fact_checking_v2'
    target.mkdir(parents=True,exist_ok=True)
    scope={'DATA_DIR':ROOT/'databases/suf','RUN_DIR':target}
    exec(next(c['source'] for c in cells if c['id']=='data'),scope)
    print('CHECK_DATA_OK: celda real ejecutada contra JSONL locales; no se cargó el modelo.')
