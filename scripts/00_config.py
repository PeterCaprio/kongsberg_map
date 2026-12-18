"""Shared extent / constants. EPSG:25832 (ETRS89 / UTM 32N)."""
X0, X1 = 528400, 539800          # map face extent (m)
Y0, Y1 = 6608700, 6619820
BUF = 400                        # data buffer
RES = 2.0                        # DEM resolution (m)
import glob
KOMMUNER = ['3303', '3314']     # Kongsberg, Øvre Eiker (NE corner of the frame)
def gdbs(kind):  # kind in n50, stedsnavn, bygning
    return [glob.glob(f'data/raw/{kind}_{k}/*.gdb')[0] for k in KOMMUNER]
