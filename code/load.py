import re
def load(fn):
    s=open(fn).read().replace('\\\n','')
    pairs=re.findall(r'\[\s*(\d+),\s*(\d+)\s*\]',s)
    E=[(int(a)-1,int(b)-1) for a,b in pairs]
    return E
