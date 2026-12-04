import json, glob, os, sys, re
import pandas as pd, numpy as np
import gender_guesser.detector as gd
base = sys.argv[1]; out = sys.argv[2]
G = gd.Detector(case_sensitive=False)
TOP = ['berkeley.edu','stanford.edu','mit.edu','cmu.edu','cs.cmu.edu','google.com','deepmind.com','fb.com','openai.com',
       'microsoft.com','nyu.edu','umontreal.ca','iro.umontreal.ca','toronto.edu','cs.toronto.edu','ox.ac.uk','cam.ac.uk',
       'princeton.edu','washington.edu','cornell.edu','harvard.edu','eth.ch','ethz.ch','ucl.ac.uk','caltech.edu','inf.ethz.ch','gatech.edu','illinois.edu','uw.edu','cs.washington.edu']
def top(dom):
    return any(dom==t or dom.endswith('.'+t) for t in TOP)
rows=[]
for split in ['train','dev','test']:
    for f in glob.glob(f'{base}/{split}/reviews/*.json'):
        d=json.load(open(f)); pid=d['id']
        revs={}
        for r in d['reviews']:
            if 'RECOMMENDATION' in r and 'AnonReviewer' in str(r.get('OTHER_KEYS','')):
                revs[r['OTHER_KEYS']]=r
        scores=[float(r['RECOMMENDATION']) for r in revs.values()]
        conf=[float(r['REVIEWER_CONFIDENCE']) for r in revs.values() if r.get('REVIEWER_CONFIDENCE')]
        emails=[]; 
        pp=f'{base}/{split}/parsed_pdfs/{pid}.pdf.json'
        if os.path.exists(pp):
            m=json.load(open(pp)).get('metadata',{}); emails=m.get('emails') or []
        doms=[e.split('@')[-1].lower().strip() for e in emails if '@' in e]
        authors=[a.strip() for a in str(d.get('authors','')).split(',') if a.strip()]
        first=authors[0].split()[0] if authors else ''
        g=G.get_gender(first) if first else 'unknown'
        rows.append(dict(id=pid, title=d['title'], accepted=str(d['accepted'])=='True', n_authors=len(authors),
            n_reviews=len(scores), mean_score=np.mean(scores) if scores else np.nan, sd_score=np.std(scores) if len(scores)>1 else np.nan,
            mean_conf=np.mean(conf) if conf else np.nan, n_emails=len(doms), domains=';'.join(sorted(set(doms))),
            any_top=any(top(x) for x in doms) if doms else np.nan,
            industry=any(x.endswith(('google.com','deepmind.com','fb.com','microsoft.com','openai.com','ibm.com','nvidia.com','baidu.com')) for x in doms) if doms else np.nan,
            first_author_gender={'male':'male','mostly_male':'male','female':'female','mostly_female':'female'}.get(g,'unknown'),
            abstract_len=len(str(d.get('abstract','')).split())))
df=pd.DataFrame(rows); df.to_csv(out,index=False); print(df.shape); print(df.isna().sum()[['mean_score','any_top']])
