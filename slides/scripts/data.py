import pandas as pd, numpy as np, io
import os
p=os.path.join(os.path.dirname(__file__),"..","..","data","raw","DryBeanDataset","Dry_Bean_Dataset.arff")
txt=open(p,encoding='latin1').read()
attrs=[l.split()[1] for l in txt.splitlines() if l.lower().startswith('@attribute')]
body=txt[txt.lower().index('@data')+5:]
df=pd.read_csv(io.StringIO(body),header=None,names=attrs)
def load():
    return df.drop_duplicates().reset_index(drop=True)
if __name__=="__main__":
    print(attrs); print(len(df)); d=load(); print(len(d))
    vc=d['Class'].value_counts(); print(vc, (vc/len(d)).round(4), vc.max()/vc.min())
    print(d.groupby('Class')[['Area','MajorAxisLength','MinorAxisLength','AspectRation','roundness','Solidity','Extent','Eccentricity']].mean().round(3))
