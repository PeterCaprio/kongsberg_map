"""Build aligned 2 m rasters on the DEM grid: landcover class, tree species, canopy height, building mask."""
import numpy as np, rasterio, geopandas as gpd, sys, warnings
from rasterio.features import rasterize
from scipy import ndimage as ndi
from PIL import Image
warnings.filterwarnings('ignore')
dtm_src=rasterio.open('data/proc/dtm.tif'); dtm=dtm_src.read(1); tr=dtm_src.transform; H,W=dtm.shape
dom=rasterio.open('data/proc/dom.tif').read(1)
chm=np.clip(dom-dtm,0,45).astype('float32')
sys.path.insert(0,'scripts'); from importlib import import_module; C=import_module('00_config'); import pandas as pd
ar=gpd.GeoDataFrame(pd.concat([gpd.read_file(g,layer='N50_Arealdekke_omrade',bbox=(527900,6608200,540300,6620300)) for g in C.gdbs('n50')]),crs=25832)
# class ids
CL={'Skog':1,'Myr':2,'DyrketMark':3,'ÅpentOmråde':4,'Innsjø':5,'InnsjøRegulert':5,'Elv':5,
    'Tettbebyggelse':6,'BymessigBebyggelse':6,'Industriområde':7,'SportIdrettPlass':8,'Park':8,'Gravplass':8,
    'Golfbane':8,'Alpinbakke':4,'Steinbrudd':9,'Steintipp':9}
ar['cid']=ar.objtype.map(CL).fillna(4).astype(int)
order=[4,1,3,2,6,7,8,9,5]  # later overwrite earlier
shapes=[]
for c in order: shapes+= [(g,c) for g in ar[ar.cid==c].geometry]
lc=rasterize(shapes,out_shape=(H,W),transform=tr,fill=4,dtype='uint8')
# tree species from NIBIO SR16 WMS render (gran=green, furu=tan, lauv=pale yellow)
im=np.array(Image.open('data/raw/sr16_treslag.png').convert('RGBA')).astype(int)
sp=np.zeros(im.shape[:2],'uint8')
for k,rgb in {1:(82,176,56),2:(205,170,101),3:(255,220,130)}.items():
    sp[(abs(im[...,0]-rgb[0])<12)&(abs(im[...,1]-rgb[1])<12)&(abs(im[...,2]-rgb[2])<12)&(im[...,3]>0)]=k
# resample species to DEM grid (nearest), then smooth class edges with a soft majority
zy,zx=H/sp.shape[0],W/sp.shape[1]
spf=ndi.zoom(sp,(zy,zx),order=0)[:H,:W]
if spf.shape!=(H,W): spf=np.pad(spf,((0,H-spf.shape[0]),(0,W-spf.shape[1])),mode='edge')
probs=np.stack([ndi.gaussian_filter((spf==k).astype("float32"),4.0) for k in (0,1,2,3)])
spf=probs.argmax(0).astype('uint8')
# buildings: tall, smooth surface near a registered building point
b=gpd.GeoDataFrame(pd.concat([gpd.read_file(g,layer='bygning',bbox=(527900,6608200,540300,6620300)) for g in C.gdbs('bygning')]),crs=25832)
bp=rasterize([(g,1) for g in b.geometry],out_shape=(H,W),transform=tr,fill=0,dtype='uint8')
# buildings: smooth (planar) raised surfaces connected to a registered building point
lap=np.abs(ndi.laplace(dom))
cand=(chm>2.0)&(lap<1.2)&ndi.binary_dilation(bp>0,iterations=12)
lab,n=ndi.label(cand)
hit=np.unique(lab[ndi.binary_dilation(bp>0,iterations=3)&(lab>0)])
bld=np.isin(lab,hit)
bld=ndi.binary_closing(bld,iterations=1); bld=ndi.binary_fill_holes(bld); bld=ndi.binary_opening(bld,iterations=1)
np.savez_compressed('data/proc/layers.npz',lc=lc,sp=spf,chm=chm,bld=bld.astype('uint8'),bp=bp)
print('lc',np.bincount(lc.ravel()),'sp',np.bincount(spf.ravel()),'bld px',bld.sum(),'pts',len(b))
