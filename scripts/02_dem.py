"""Download Kartverket NHM DTM (terrain) and DOM (surface) at 2 m via WCS, tiled; mosaic to data/proc/*.tif"""
import requests, numpy as np, rasterio, os, sys, time
from rasterio.merge import merge
sys.path.insert(0,'scripts'); from importlib import import_module
C=import_module('00_config')
os.makedirs('data/raw/dem',exist_ok=True)
x0,x1,y0,y1=C.X0-C.BUF,C.X1+C.BUF,C.Y0-C.BUF,C.Y1+C.BUF
T=4000  # tile size m
for kind,cov in [('dtm','NHM_DTM_25832'),('dom','NHM_DOM_25832')]:
    files=[]
    for tx in np.arange(x0,x1,T):
        for ty in np.arange(y0,y1,T):
            bx1,by1=min(tx+T,x1),min(ty+T,y1)
            fn=f'data/raw/dem/{kind}_{int(tx)}_{int(ty)}.tif'
            if not os.path.exists(fn):
                w,h=int((bx1-tx)/C.RES),int((by1-ty)/C.RES)
                url=(f'https://wcs.geonorge.no/skwms1/wcs.hoyde-{kind}-nhm-25832?service=WCS&version=1.0.0&request=GetCoverage'
                     f'&coverage={cov}&crs=EPSG:25832&bbox={tx},{ty},{bx1},{by1}&width={w}&height={h}&format=GeoTIFF')
                for a in range(4):
                    r=requests.get(url,timeout=300)
                    if r.ok and r.content[:2] in (b'II',b'MM'): open(fn,'wb').write(r.content); break
                    print('retry',r.status_code,r.text[:200]); time.sleep(5)
            files.append(fn)
    src=[rasterio.open(f) for f in files]
    arr,tr=merge(src); prof=src[0].profile; prof.update(width=arr.shape[2],height=arr.shape[1],transform=tr,compress='deflate',tiled=True)
    with rasterio.open(f'data/proc/{kind}.tif','w',**prof) as d: d.write(arr)
    print(kind,arr.shape,np.nanmin(arr),np.nanmax(arr),prof['dtype'],prof.get('nodata'))
