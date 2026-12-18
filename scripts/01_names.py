"""Join Kartverket SSR place names (stedsnavn) to their locations; save data/proc/names.gpkg."""
import geopandas as gpd, pandas as pd, warnings
warnings.filterwarnings('ignore')
import sys; sys.path.insert(0,'scripts'); from importlib import import_module; C=import_module('00_config')
outs=[]
for S in C.gdbs('stedsnavn'):
    sn=pd.DataFrame(gpd.read_file(S,layer='stedsnavn',ignore_geometry=True))
    sk=pd.DataFrame(gpd.read_file(S,layer='skrivemate',ignore_geometry=True))
    rows=[]
    for lay in ['sted_posisjon','sted_multipunkt','sted_senterlinje','sted_omrade']:
        g=gpd.read_file(S,layer=lay)
        df=pd.DataFrame({'objid':g.lokalid.astype(int),'type':g.navneobjekttype,'group':g.navneobjektgruppe,
                         'rank':g.sortering,'geomkind':lay,
                         'shape_wkt':[x.wkt if lay!='sted_posisjon' else '' for x in g.geometry],
                         'x':[x.representative_point().x for x in g.geometry],
                         'y':[x.representative_point().y for x in g.geometry]})
        rows.append(df)
    g=pd.concat(rows)
    nm=sn.merge(sk,left_on='objid',right_on='stedsnavn_fk',suffixes=('_sn','_sk'))
    nm=nm.sort_values(['stedsnavnnummer','skrivematenummer']).drop_duplicates('sted_fk')
    out=g.merge(nm[['sted_fk','komplettskrivemate']],left_on='objid',right_on='sted_fk').rename(columns={'komplettskrivemate':'name'})
    out=gpd.GeoDataFrame(out.drop(columns=['sted_fk']),geometry=gpd.points_from_xy(out.x,out.y),crs=25832)
    outs.append(out)
out=gpd.GeoDataFrame(pd.concat(outs),crs=25832)
out.to_file('data/proc/names.gpkg',driver='GPKG'); print(len(out))
