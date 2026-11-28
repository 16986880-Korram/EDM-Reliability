from __future__ import annotations
import math, re
from typing import Optional, Tuple
from pyproj import Transformer

_BNG_TO_WGS84 = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
_WGS84_TO_BNG = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)


def os_grid_ref_to_en(grid_ref: str) -> Optional[Tuple[float,float]]:
    """Convert common 2-letter OS grid reference (e.g. SK679153) to easting/northing.
    Returns centre of the referenced grid cell.
    """
    if not grid_ref: return None
    s=re.sub(r"\s+","",str(grid_ref).upper())
    m=re.fullmatch(r"([A-HJ-Z])([A-HJ-Z])(\d*)", s)
    if not m: return None
    l1,l2,digits=m.groups()
    if len(digits)%2 or len(digits)>10: return None
    def idx(ch):
        i=ord(ch)-ord('A')
        if i>7: i-=1  # skip I
        return i
    i1,i2=idx(l1),idx(l2)
    e100=((i1-2)%5)*5 + (i2%5)
    n100=(19-(i1//5)*5) - (i2//5)
    if e100<0 or e100>6 or n100<0 or n100>12: return None
    half=len(digits)//2
    if half:
        e_digits=digits[:half]; n_digits=digits[half:]
        scale=10**(5-half)
        e=e100*100000 + int(e_digits)*scale + scale/2
        n=n100*100000 + int(n_digits)*scale + scale/2
    else:
        e=e100*100000+50000; n=n100*100000+50000
    return float(e),float(n)


def en_to_wgs84(easting: float, northing: float) -> Tuple[float,float]:
    lon,lat=_BNG_TO_WGS84.transform(float(easting),float(northing))
    return lat,lon


def wgs84_to_en(lat: float, lon: float) -> Tuple[float,float]:
    e,n=_WGS84_TO_BNG.transform(float(lon),float(lat))
    return e,n


def haversine_km(lat1,lon1,lat2,lon2):
    r=6371.0088
    p1,p2=math.radians(float(lat1)),math.radians(float(lat2))
    dp=math.radians(float(lat2)-float(lat1)); dl=math.radians(float(lon2)-float(lon1))
    a=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2*r*math.asin(math.sqrt(a))
