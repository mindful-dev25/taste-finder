import tarfile,gzip,json,collections
t=tarfile.open('data/raw/abo-listings.tar'); c=collections.Counter(); ex={}; st=collections.defaultdict(collections.Counter); seen=set()
for m in t:
    if not m.name.endswith('.json.gz'): continue
    for l in gzip.open(t.extractfile(m),'rt',encoding='utf8'):
        r=json.loads(l)
        if r['item_id'] in seen: continue
        seen.add(r['item_id']); p=(r.get('product_type') or [{}])[0].get('value'); c[p]+=1
        for s in r.get('style',[]):
            if s.get('language_tag','').startswith('en'): st[p][s['value']]+=1
            break
F='CHAIR SOFA TABLE LAMP LIGHT_FIXTURE BED STOOL_SEATING BENCH OTTOMAN DESK DRESSER CABINET SHELF RUG HOME_MIRROR HEADBOARD FURNITURE HOME_FURNITURE_AND_DECOR VASE LOVESEAT ACCENT_FURNITURE'.split()
print(len(seen)); print([(k,v) for k,v in c.most_common(400) if v>25 and k and 'CELL' not in k][:90])
for f in ('CHAIR','SOFA','TABLE'): print(f,st[f].most_common(25))
