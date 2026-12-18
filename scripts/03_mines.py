"""Fetch NGU fact sheets for silver registrations in/near the frame; extract history text, depth & discovery year."""
import json, re, html, os, requests, time, sys
import geopandas as gpd
sys.path.insert(0,'scripts'); from importlib import import_module; C=import_module('00_config')
d=gpd.read_file('data/raw/ngu_malmregistrering.geojson').to_crs(25832)
d=d.cx[C.X0-200:C.X1+200, C.Y0-200:C.Y1+200]
d=d[d['ressursUndertype'].isin(['Sølv','Bly','Kobber','Sink','Sulfider'])]
rows=[]
for _,r in d.iterrows():
    oid=r['identifikasjon.lokalId']; fn=f'data/raw/faktaark/{oid}.html'
    if not os.path.exists(fn):
        t=requests.get(r['faktaarkURL'],timeout=60).text; open(fn,'w').write(t); time.sleep(0.3)
    t=open(fn).read(); t=re.sub(r'<script.*?</script>|<style.*?</style>','',t,flags=re.S)
    t=re.sub(r'\s+',' ',html.unescape(re.sub(r'<[^>]+>',' ',t)))
    hist=t.split('Historikk',1)[1] if 'Historikk' in t else ''
    prod=re.search(r'Historisk produksjon ([\d\.,]+ \w+)',t)
    depth=[int(x) for x in re.findall(r'dyp(?:et)?\s+(?:på|av)\s+(?:ca\.?\s*)?(\d{2,4})\s*m',hist)]
    found=re.search(r'funnet\s+(?:i\s+)?(?:år\s+)?(1[5-9]\d\d)',hist)
    rows.append(dict(id=oid,name=r['navnRåstoffobj'],metal=r['ressursUndertype'],
        depth=max(depth) if depth else None, found=int(found.group(1)) if found else None,
        prod=prod.group(1) if prod else None, hist=hist[:1500],
        x=r.geometry.x,y=r.geometry.y))
json.dump(rows,open('data/proc/mines.json','w'),ensure_ascii=False,indent=1)
print(len(rows))
for r in sorted(rows,key=lambda r:-(r['depth'] or 0))[:40]: print(r['name'],'|',r['metal'],'|',r['depth'],'|',r['found'],'|',r['prod'])
