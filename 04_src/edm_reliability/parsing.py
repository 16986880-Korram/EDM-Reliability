from __future__ import annotations
import csv, hashlib, io, re, warnings, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from .utils import project_root, snake, norm_text, norm_id, utc_parse, save_table, sha256_file
from .gridref import os_grid_ref_to_en, en_to_wgs84

OPERATORS={
    "anglian":"Anglian Water","northumbrian":"Northumbrian Water","severn":"Severn Trent Water",
    "southwest":"South West Water","south west":"South West Water","southern":"Southern Water",
    "thames":"Thames Water","unitedutilities":"United Utilities","united utilities":"United Utilities",
    "welsh":"Dwr Cymru Welsh Water","dwr":"Dwr Cymru Welsh Water","wessex":"Wessex Water",
    "yorkshire":"Yorkshire Water","anh":"Anglian Water","aws":"Anglian Water",
    "nes":"Northumbrian Water","nwl":"Northumbrian Water","sve":"Severn Trent Water","svt":"Severn Trent Water",
    "swb":"South West Water","sww":"South West Water","srn":"Southern Water","tms":"Thames Water",
    "tw":"Thames Water","uu":"United Utilities","wsh":"Dwr Cymru Welsh Water","dcww":"Dwr Cymru Welsh Water",
    "wsx":"Wessex Water","yky":"Yorkshire Water","yws":"Yorkshire Water",
}


def infer_operator(name: str) -> str:
    s=re.sub(r"[^a-z]+"," ",str(name).lower()).strip(); compact=s.replace(" ",""); tokens=set(s.split())
    for k,v in OPERATORS.items():
        if len(k)<=3: continue
        if k in s or k.replace(" ","") in compact: return v
    for k,v in OPERATORS.items():
        if len(k)<=4 and k in tokens: return v
    return "UNKNOWN"


def infer_year(name: str) -> int | None:
    m=re.search(r"(20(?:1[0-9]|2[0-9]))",str(name))
    return int(m.group(1)) if m else None


def _norm_filename(text: str) -> str:
    s=re.sub(r"\s*\(\d+\)\s*(?=\.[^.]+$)","",str(text))
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def infer_detailed_identity(path: Path) -> tuple[str, int | None]:
    root=project_root(); manifest=root/"08_manifests"/"expected_detailed_operator_files.csv"
    path_norm=_norm_filename(path.name)
    if manifest.exists():
        exp=pd.read_csv(manifest)
        exact=[]
        for r in exp.itertuples(index=False):
            e=_norm_filename(r.expected_filename)
            if path_norm==e: return str(r.operator),int(r.year)
            # tolerate browser/OS duplicate suffixes such as "(1)"
            if path_norm.startswith(e) or e.startswith(path_norm): exact.append((str(r.operator),int(r.year)))
        if len(set(exact))==1: return exact[0]
    try: context=str(path.relative_to(root))
    except Exception: context=str(path)
    return infer_operator(context), infer_year(context)


def _find_col(cols, patterns, required=False):
    norm={c:snake(c) for c in cols}
    for pat in patterns:
        rx=re.compile(pat)
        for c,n in norm.items():
            if rx.search(n): return c
    if required: raise KeyError(f"Could not find column matching {patterns}; columns={list(cols)}")
    return None


ID_PATTERNS=[r"^unique_id$",r"unique.*id",r"unqiue.*id",r"^site_id$",r"site.*id",r"edm.*id",r"asset.*id",r"outfall.*id",r"overflow.*id",r"permit.*id",r"permit.*reference",r"water.*company.*reference",r"monitor.*point.*id",r"reference.*number"]
NAME_PATTERNS=[r"^site_name$",r"site.*name",r"overflow.*name",r"asset.*name",r"outfall.*name",r"location.*name",r"site.*description"]
START_PATTERNS=[r"discharge.*start",r"discharge.*strat",r"event.*start",r"spill.*start",r"activation.*(date|time)?",r"start.*date",r"start.*time",r"date.*start",r"^start$",r"^start_",r"^from$",r"from.*date",r"^on$",r"on.*date",r"on_time",r"event_on"]
STOP_PATTERNS=[r"discharge.*stop",r"discharge.*end",r"event.*stop",r"event.*end",r"spill.*end",r"spill.*stop",r"deactivation.*(date|time)?",r"stop.*date",r"stop.*time",r"end.*date",r"end.*time",r"date.*stop",r"date.*end",r"^stop$",r"^stop_",r"^end$",r"^end_",r"^to$",r"to.*date",r"^off$",r"off.*date",r"off_time",r"event_off"]
COORD_PATTERNS={
    "grid_reference":[r"grid.*ref",r"national.*grid",r"outlet.*ngr",r"^ngr$"],
    "easting":[r"^easting$",r"outlet.*easting",r"x.*coordinate"],
    "northing":[r"^northing$",r"outlet.*northing",r"y.*coordinate"],
    "lat":[r"^lat$",r"latitude"],
    "lon":[r"^lon$",r"^long$",r"longitude"],
}


def _unique_columns(cols):
    """Make flattened multi-row headers deterministic even when labels repeat."""
    seen={} ; out=[]
    for i,c in enumerate(cols):
        base=str(c).strip() if str(c).strip() else f"column_{i}"
        n=seen.get(base,0); seen[base]=n+1
        out.append(base if n==0 else f"{base}__{n+1}")
    return out


def _parse_datetime_candidate(series: pd.Series, source_year: int|None=None) -> tuple[pd.Series,float,float]:
    """Parse a possible timestamp column and score usable/year-consistent values."""
    parsed=utc_parse(series)
    nonblank=series.astype('string').str.strip().replace('',pd.NA).notna()
    denom=max(int(nonblank.sum()),1)
    frac=float(parsed.notna().sum()/denom)
    if source_year is None or parsed.notna().sum()==0:
        year_frac=1.0
    else:
        year_frac=float((parsed.dropna().dt.year==int(source_year)).mean())
    return parsed,frac,year_frac


def _combine_date_time(date_s: pd.Series, time_s: pd.Series) -> pd.Series:
    d=date_s.astype('string').str.strip().fillna('')
    t=time_s.astype('string').str.strip().fillna('')
    return (d+' '+t).str.strip()


def _role_name_score(name: str, role: str) -> float:
    n=snake(name); score=0.0
    starts=('start','strat','from','on','begin','activation','open')
    ends=('stop','end','to','off','finish','deactivation','close')
    words=starts if role=='start' else ends
    if any(w in n.split('_') for w in words): score+=4
    if any(w in n for w in words): score+=2
    if 'discharge' in n or 'event' in n or 'spill' in n or 'edm' in n: score+=1
    if 'date' in n or 'time' in n or 'timestamp' in n: score+=1
    if 'duration' in n: score-=5
    return score


def _resolve_role_timestamp(df: pd.DataFrame, role: str, source_year: int|None=None):
    """Resolve a start/end timestamp, including split date + time fields.

    Returns (parsed_series, provenance_label, confidence_score). Split date/time
    pairs are intentionally evaluated before single named columns to avoid
    silently dropping the time component.
    """
    cols=list(df.columns)
    role_words=('start','strat','from','on','begin','activation','open') if role=='start' else ('stop','end','to','off','finish','deactivation','close')

    # 1) split role-specific date + time columns
    date_cols=[]; time_cols=[]
    for c in cols:
        n=snake(c)
        if not any(w in n for w in role_words): continue
        if 'date' in n: date_cols.append(c)
        if 'time' in n: time_cols.append(c)
    split=[]
    for dc in date_cols:
        for tc in time_cols:
            if dc==tc: continue
            combined=_combine_date_time(df[dc],df[tc])
            parsed,frac,yf=_parse_datetime_candidate(combined,source_year)
            score=12+5*frac+3*yf+_role_name_score(dc,role)+_role_name_score(tc,role)
            if frac>=0.45 and yf>=0.25:
                split.append((score,dc,tc,parsed))
    if split:
        best=max(split,key=lambda x:x[0])
        return best[3],f"{best[1]} + {best[2]}",best[0]

    # 2) combined named columns
    candidates=[]
    for c in cols:
        ns=_role_name_score(c,role)
        if ns<=0: continue
        parsed,frac,yf=_parse_datetime_candidate(df[c],source_year)
        score=ns+5*frac+3*yf
        candidates.append((score,frac,yf,c,parsed))
    good=[x for x in candidates if x[1]>=0.45 and x[2]>=0.25]
    if good:
        best=max(good,key=lambda x:x[0])
        return best[4],str(best[3]),best[0]
    return None,None,-1.0


def _resolve_event_timestamps(df: pd.DataFrame, source_year: int|None=None):
    """Resolve start/stop timestamps using names first, then value-based inference."""
    start,slab,ss=_resolve_role_timestamp(df,'start',source_year)
    stop,elab,es=_resolve_role_timestamp(df,'end',source_year)
    if start is not None and stop is not None and slab!=elab:
        both=start.notna()&stop.notna()
        if both.any():
            ordered=float((stop[both]>=start[both]).mean())
            if ordered>=0.60:
                return start,stop,slab,elab,'named'

    # Generic value-based fallback: official files sometimes use unusual labels.
    parsed=[]
    for c in df.columns:
        # Exclude obvious identifiers/coordinates and numeric duration fields.
        n=snake(c)
        if any(k in n for k in ['duration','easting','northing','latitude','longitude','count','permit','unique_id','site_id']):
            continue
        ps,frac,yf=_parse_datetime_candidate(df[c],source_year)
        if frac>=0.55 and yf>=0.40:
            parsed.append((c,ps,frac,yf))
    best=None
    for i,(c1,p1,f1,y1) in enumerate(parsed):
        for c2,p2,f2,y2 in parsed:
            if c1==c2: continue
            both=p1.notna()&p2.notna()
            if int(both.sum())<max(3,int(0.20*len(df))): continue
            delta=(p2[both]-p1[both]).dt.total_seconds()/60.0
            ordered=float((delta>=0).mean())
            plausible=float(((delta>=0)&(delta<=60*24*31)).mean())
            name_bonus=_role_name_score(c1,'start')+_role_name_score(c2,'end')
            score=8*ordered+5*plausible+f1+f2+y1+y2+name_bonus
            if ordered>=0.70 and plausible>=0.65 and (best is None or score>best[0]):
                best=(score,c1,c2,p1,p2)
    if best is not None:
        return best[3],best[4],str(best[1]),str(best[2]),'value_inferred'
    raise KeyError(f"Could not resolve start/end timestamps; columns={list(df.columns)}")


def _fallback_site_columns(df: pd.DataFrame, event_start: pd.Series, event_stop: pd.Series):
    """Choose a stable site field when company-specific headers are unusual."""
    idc=_find_col(df.columns,ID_PATTERNS); namec=_find_col(df.columns,NAME_PATTERNS)
    if idc is not None or namec is not None:
        return idc,namec,''
    n=max(len(df),1); scored=[]
    for c in df.columns:
        sn=snake(c)
        if any(k in sn for k in ['start','stop','end','date','time','duration','easting','northing','latitude','longitude']): continue
        s=df[c].astype('string').str.strip().replace('',pd.NA)
        non=s.notna().sum()
        if non<max(3,int(0.05*n)): continue
        nun=s.nunique(dropna=True); repeat=1-(nun/max(non,1))
        header=0
        if any(k in sn for k in ['site','asset','location','overflow','outfall','permit','reference','monitor','point','id','name']): header=5
        score=header+2*repeat+min(non/n,1)
        scored.append((score,c))
    if scored:
        c=max(scored)[1]
        return c,None,f'fallback_site_column:{c}'
    return None,None,'coordinate_or_generated_site_key'


def _detect_detailed_header_by_values(raw: pd.DataFrame, source_year: int|None=None, max_rows: int=250):
    """Fallback header detector based on timestamp values rather than vendor labels."""
    n=min(max_rows,len(raw)); best=None
    for i in range(max(0,n-2)):
        if int(raw.iloc[i].notna().sum())<2: continue
        for depth in (1,2,3,4):
            if i+depth>=n: continue
            cols=[]
            for j in range(len(raw.columns)):
                parts=[]
                for r in range(i,i+depth):
                    v=raw.iat[r,j]
                    if pd.notna(v) and str(v).strip() and str(v).lower()!='nan': parts.append(str(v).strip())
                cols.append(' '.join(dict.fromkeys(parts)))
            cols=_unique_columns(cols)
            sample=raw.iloc[i+depth:min(n,i+depth+100)].copy()
            sample.columns=cols[:len(sample.columns)]
            sample=sample.dropna(how='all')
            if len(sample)<3: continue
            try:
                st,en,sl,el,mode=_resolve_event_timestamps(sample,source_year)
            except Exception:
                continue
            both=st.notna()&en.notna()
            if not both.any(): continue
            ordered=float((en[both]>=st[both]).mean())
            coverage=float(both.mean())
            score=10*coverage+5*ordered-0.03*i-0.05*(depth-1)
            if best is None or score>best[0]: best=(score,i,depth,cols,mode)
    return None if best is None else (best[1],best[2],best[3])


def _header_score(values) -> float:
    vals=[snake(v) for v in values if pd.notna(v) and str(v).strip()]
    if not vals: return -1
    has_start=any(any(re.search(p,v) for p in START_PATTERNS) for v in vals)
    has_stop=any(any(re.search(p,v) for p in STOP_PATTERNS) for v in vals)
    has_id=any(any(re.search(p,v) for p in ID_PATTERNS+NAME_PATTERNS) for v in vals)
    score=(6 if has_start else 0)+(6 if has_stop else 0)+(2 if has_id else 0)+min(len(vals),12)/12
    return score if has_start and has_stop else -1


def _detect_detailed_header(raw: pd.DataFrame, max_rows: int=1000) -> tuple[int,int,list[str]] | None:
    """Return (header_start, header_rows, flattened_column_names)."""
    n=min(max_rows,len(raw)); best=None
    for i in range(n):
        row=raw.iloc[i].tolist(); s1=_header_score(row)
        if s1>=0:
            cols=[str(v).strip() if pd.notna(v) else "" for v in row]
            cand=(s1,i,1,cols)
            if best is None or cand[0]>best[0]: best=cand
        # Some workbooks split descriptors across two or three header rows.
        for depth in (2,3):
            if i+depth>n: continue
            cols=[]
            width=max(len(raw.columns),1)
            for j in range(width):
                parts=[]
                for r in range(i,i+depth):
                    v=raw.iat[r,j]
                    if pd.notna(v) and str(v).strip() and str(v).lower()!="nan": parts.append(str(v).strip())
                cols.append(" ".join(dict.fromkeys(parts)))
            sc=_header_score(cols)-0.05*(depth-1)
            if sc>=0:
                cand=(sc,i,depth,cols)
                if best is None or cand[0]>best[0]: best=cand
    if best is None: return None
    return best[1],best[2],_unique_columns(best[3])


def _decode_sample(path:Path, max_bytes:int=2_000_000) -> tuple[str,str]:
    b=path.read_bytes()[:max_bytes]
    for enc in ("utf-8-sig","utf-8","cp1252","latin1"):
        try: return b.decode(enc),enc
        except UnicodeDecodeError: pass
    return b.decode("latin1",errors="replace"),"latin1"


def _detect_csv_layout(path:Path, max_lines:int=1000) -> tuple[str,int,str]:
    """Detect delimiter and physical header start, preserving quoted multiline headers.

    Some official EDM CSVs contain embedded newlines inside quoted header cells
    (notably Yorkshire 2024). Splitting the file with ``str.splitlines`` turns
    the first data row into a false header. ``csv.reader.line_num`` lets us
    inspect logical CSV records while retaining the physical line offset needed
    by pandas ``skiprows``.
    """
    text,enc=_decode_sample(path)
    best=None
    for delim in [",",";","\t","|"]:
        try:
            reader=csv.reader(io.StringIO(text),delimiter=delim)
            previous_end=0
            for logical_i,vals in enumerate(reader):
                if logical_i>=max_lines: break
                start_line=previous_end
                previous_end=reader.line_num
                sc=_header_score(vals)
                if sc>=0:
                    cand=(sc,len(vals),-start_line,delim,start_line)
                    if best is None or cand>best: best=cand
        except Exception:
            continue
    if best is None:
        raise RuntimeError(f"No start/stop header detected in CSV {path.name}")
    return best[3],best[4],enc


def _read_csv_after_header(path:Path) -> tuple[pd.DataFrame,int,str]:
    sep,h,enc=_detect_csv_layout(path)
    # Starting the parser at the detected header avoids tokenisation failures caused by preamble rows.
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            df=pd.read_csv(path,encoding=enc,sep=sep,skiprows=h,header=0,engine="python",dtype="string",on_bad_lines="warn")
        bad=[str(x.message) for x in w if "Skipping line" in str(x.message)]
        if bad:
            log=project_root()/"09_logs"/"detailed_csv_bad_line_warnings.log"; log.parent.mkdir(parents=True,exist_ok=True)
            with log.open("a",encoding="utf-8") as f:
                for msg in bad: f.write(f"{path}: {msg}\n")
        return df,h,sep
    except Exception as e:
        raise RuntimeError(f"Unable to read detailed CSV {path.name} after detected header row {h+1}: {e}") from e


def _looks_like_xlsx(path: Path) -> bool:
    """Detect OOXML workbooks by content, not filename extension.

    The official Thames 2024 release is named ``*.csv`` but its bytes are an
    XLSX/OOXML ZIP workbook. Relying on the extension therefore makes a valid
    official source impossible to parse.
    """
    try:
        if not zipfile.is_zipfile(path):
            return False
        with zipfile.ZipFile(path) as z:
            names=set(z.namelist())
            return "[Content_Types].xml" in names and "xl/workbook.xml" in names
    except Exception:
        return False


def _read_detailed_candidate(path: Path) -> tuple[str,pd.DataFrame,int]:
    suffix=path.suffix.lower()
    is_xlsx=_looks_like_xlsx(path)
    if suffix==".csv" and not is_xlsx:
        df,h,_=_read_csv_after_header(path); return "",df,h
    if is_xlsx or suffix in {".xlsx",".xlsm",".xls"}:
        try: book=pd.ExcelFile(path,engine="openpyxl")
        except Exception as e: raise RuntimeError(f"Unable to open workbook {path.name}: {e}") from e
        candidates=[]
        for sh in book.sheet_names:
            try:
                raw=pd.read_excel(path,sheet_name=sh,header=None,nrows=1000,engine="openpyxl",dtype=object)
                found=_detect_detailed_header(raw)
                if found is None:
                    found=_detect_detailed_header_by_values(raw,infer_year(str(path)))
                if found is None: continue
                h,depth,cols=found
                cols=_unique_columns(cols)
                if depth==1:
                    df=pd.read_excel(path,sheet_name=sh,header=h,engine="openpyxl",dtype=object)
                else:
                    full=pd.read_excel(path,sheet_name=sh,header=None,engine="openpyxl",dtype=object)
                    df=full.iloc[h+depth:].copy(); df.columns=cols[:len(df.columns)]
                df=df.dropna(how="all"); df.columns=[str(c).strip() for c in df.columns]
                sc=_header_score(df.columns)
                candidates.append((sc,len(df),sh,df,h,depth))
            except Exception:
                continue
        if not candidates: raise RuntimeError(f"No detailed-event table/header detected in workbook {path.name}")
        _,_,sh,df,h,_=max(candidates,key=lambda x:(x[0],x[1])); return sh,df,h
    raise ValueError(f"Unsupported detailed file {path}")


def _extract_archives(folder:Path,out:Path) -> list[Path]:
    """Extract ZIPs safely and return unique data files.

    If archives exist they are authoritative. Loose files are used only when no ZIP is present,
    preventing accidental double ingestion after users manually extract the same archive.
    """
    out.mkdir(parents=True,exist_ok=True); files=[]; zips=sorted(folder.glob("*.zip"))
    if zips:
        for zpath in zips:
            if not zipfile.is_zipfile(zpath): raise RuntimeError(f"Invalid ZIP archive: {zpath.name}")
            zdir=out/zpath.stem
            if zdir.exists():
                import shutil; shutil.rmtree(zdir)
            zdir.mkdir(parents=True,exist_ok=True)
            with zipfile.ZipFile(zpath) as z:
                bad=z.testzip()
                if bad: raise RuntimeError(f"Corrupt ZIP {zpath.name}; first bad member: {bad}")
                for member in z.infolist():
                    if member.is_dir(): continue
                    target=(zdir/member.filename).resolve()
                    if not str(target).startswith(str(zdir.resolve())): raise ValueError(f"Unsafe ZIP member: {member.filename}")
                    z.extract(member,zdir)
            files.extend([p for p in zdir.rglob("*") if p.is_file() and p.suffix.lower() in {".csv",".xlsx",".xlsm",".xls"}])
    else:
        files.extend([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in {".csv",".xlsx",".xlsm",".xls"}])
    unique=[]; seen=set()
    for p in sorted(files):
        h=sha256_file(p)
        if h not in seen: seen.add(h); unique.append(p)
    return unique


def _coord_frame(df:pd.DataFrame,index) -> pd.DataFrame:
    out=pd.DataFrame(index=index)
    for key,pats in COORD_PATTERNS.items():
        c=_find_col(df.columns,pats); out[key]=df[c] if c else pd.NA
    for c in ["easting","northing","lat","lon"]: out[c]=pd.to_numeric(out[c],errors="coerce")
    # Convert grid refs if needed, then BNG coordinates to WGS84.
    for idx,row in out.iterrows():
        e,n=row.get("easting"),row.get("northing")
        if pd.isna(e) or pd.isna(n):
            gv=row.get("grid_reference"); conv=os_grid_ref_to_en("" if pd.isna(gv) else str(gv))
            if conv: e,n=conv; out.at[idx,"easting"]=e; out.at[idx,"northing"]=n
        if (pd.isna(row.get("lat")) or pd.isna(row.get("lon"))) and pd.notna(e) and pd.notna(n):
            try:
                lat,lon=en_to_wgs84(e,n); out.at[idx,"lat"]=lat; out.at[idx,"lon"]=lon
            except Exception: pass
    return out


def canonicalise_detailed() -> pd.DataFrame:
    root=project_root(); src=root/"01_raw"/"edm_detailed"; ext=root/"02_interim"/"edm_detailed_extracted"
    files=_extract_archives(src,ext)
    if not files: raise FileNotFoundError("No detailed EDM files found. Run acquisition or place official ZIPs in 01_raw/edm_detailed.")
    frames=[]; schema=[]
    for path in files:
        op_hint,year_hint=infer_detailed_identity(path)
        try:
            sheet,df,header_row=_read_detailed_candidate(path)
            op,year=op_hint,year_hint
            event_start,event_stop,startc,stopc,timestamp_mode=_resolve_event_timestamps(df,year)
            idc,namec,site_resolution=_fallback_site_columns(df,event_start,event_stop)
            native=df[idc].astype("string").str.strip() if idc else pd.Series(pd.NA,index=df.index,dtype="string")
            names=df[namec].astype("string").str.strip() if namec else pd.Series(pd.NA,index=df.index,dtype="string")
            out=pd.DataFrame({"operator":op,"source_year":year,"native_site_id":native,"site_name":names,
                              "event_start":event_start,"event_stop":event_stop})
            coords=_coord_frame(df,df.index)
            for c in coords: out[c]=coords[c]
            valid_identity=out.native_site_id.fillna("").str.strip().ne("") | out.site_name.fillna("").str.strip().ne("")
            # Preserve all nonblank records for QA, but remove fully blank footer rows.
            nonblank=valid_identity | out.event_start.notna() | out.event_stop.notna()
            out=out.loc[nonblank].copy()
            id_ok=out.native_site_id.notna() & out.native_site_id.fillna("").str.strip().ne("")
            name_ok=out.site_name.notna() & out.site_name.fillna("").str.strip().ne("")
            coord_ok=out.easting.notna() & out.northing.notna()
            out["site_key"]=out.operator+"|ROWGROUP|"+pd.Series(np.arange(len(out)),index=out.index).astype(str)
            out.loc[coord_ok,"site_key"]=out.loc[coord_ok,"operator"]+"|EN|"+out.loc[coord_ok,"easting"].round(1).astype(str)+"|"+out.loc[coord_ok,"northing"].round(1).astype(str)
            out.loc[name_ok,"site_key"]=out.loc[name_ok,"operator"]+"|NAME|"+out.loc[name_ok,"site_name"].map(norm_text)
            out.loc[id_ok,"site_key"]=out.loc[id_ok,"operator"]+"|ID|"+out.loc[id_ok,"native_site_id"].map(norm_id)
            out["duration_minutes"]=(out.event_stop-out.event_start).dt.total_seconds()/60.0
            out["event_year"]=out.event_start.dt.year
            out["source_file"]=str(path.relative_to(root)); out["source_sheet"]=sheet
            # row number is approximate Excel/CSV physical row; sufficient for deterministic provenance identity.
            out["source_row_number"]=np.arange(len(out))+int(header_row)+2
            prov=out.source_file.astype(str)+"|"+out.source_sheet.astype(str)+"|"+out.source_row_number.astype(str)
            out["event_uid"]=prov.map(lambda z:hashlib.sha256(z.encode("utf-8")).hexdigest()[:24])
            parse_start=float(out.event_start.notna().mean()) if len(out) else 0.0
            parse_stop=float(out.event_stop.notna().mean()) if len(out) else 0.0
            if len(out)==0 or parse_start<0.50 or parse_stop<0.50:
                raise RuntimeError(f"Timestamp parse rate too low in {path.name}: start={parse_start:.1%}, stop={parse_stop:.1%}")
            frames.append(out)
            schema.append({"file":str(path.relative_to(root)),"sheet":sheet,"rows":len(out),"operator":op,"year":year,
                           "id_column":idc or "","name_column":namec or "","site_resolution":site_resolution,
                           "start_column":startc,"stop_column":stopc,"timestamp_resolution":timestamp_mode,
                           "start_parse_fraction":parse_start,"stop_parse_fraction":parse_stop,"all_columns":" | ".join(map(str,df.columns)),"status":"ok"})
        except Exception as e:
            schema.append({"file":str(path.relative_to(root)),"sheet":"","rows":0,"operator":op_hint,"year":year_hint,
                           "error":f"{type(e).__name__}: {e}","all_columns":"","status":"failed"})
    save_table(pd.DataFrame(schema),root/"09_logs"/"detailed_schema_audit.csv")
    if not frames: raise RuntimeError("No detailed EDM table could be canonicalised; inspect 09_logs/detailed_schema_audit.csv")
    all_df=pd.concat(frames,ignore_index=True)
    inventory=all_df.groupby(["source_year","operator"],dropna=False).agg(rows=("event_uid","size"),sites=("site_key","nunique"),valid_start=("event_start",lambda s:int(s.notna().sum())),valid_stop=("event_stop",lambda s:int(s.notna().sum()))).reset_index()
    save_table(inventory,root/"09_logs"/"detailed_operator_inventory.csv")
    expected_df=pd.read_csv(root/"08_manifests"/"expected_detailed_operator_files.csv")
    expected=set((int(r.year),str(r.operator)) for r in expected_df.itertuples(index=False))
    observed=set((int(y),str(o)) for y,o in all_df[["source_year","operator"]].dropna().drop_duplicates().itertuples(index=False,name=None) if o!="UNKNOWN")
    missing=sorted(expected-observed); unknown=int((all_df.operator=="UNKNOWN").sum())
    # More than one parsed physical table for the same expected operator/year is a provenance ambiguity.
    success=pd.DataFrame(schema); success=success[success.status.eq("ok")] if "status" in success else success.iloc[0:0]
    duplicates=[]
    if len(success):
        g=success.groupby(["year","operator"]).size(); duplicates=[(int(y),str(o),int(n)) for (y,o),n in g.items() if n>1]
    if missing or unknown:
        failures=pd.DataFrame(schema); failures=failures[failures.status.eq("failed")] if "status" in failures else failures.iloc[0:0]
        detail=f"Missing expected year/operator tables: {missing}\nRows with UNKNOWN operator: {unknown}\nMulti-part parsed year/operator tables (allowed): {duplicates}\n"
        if len(failures): detail+="\nFiles that could not be parsed:\n"+failures[[c for c in ["file","operator","year","error"] if c in failures]].to_string(index=False)+"\n"
        (root/"09_logs"/"detailed_inventory_problem.txt").write_text(detail,encoding="utf-8")
        raise RuntimeError("Detailed EDM inventory incomplete/ambiguous. See 09_logs/detailed_inventory_problem.txt and detailed_schema_audit.csv")
    if duplicates:
        (root/"09_logs"/"detailed_multi_part_tables.txt").write_text(str(duplicates),encoding="utf-8")
    if all_df.event_uid.duplicated().any(): raise RuntimeError("event_uid collision detected; refusing to continue")
    save_table(all_df,root/"02_interim"/"edm_events_canonical.csv")
    return all_df


_ANNUAL_PATTERNS={
    "native_site_id":ID_PATTERNS,
    "site_name":NAME_PATTERNS,
    "grid_reference":[r"outlet.*ngr",r"grid.*ref",r"national.*grid",r"^ngr$"],
    "easting":[r"^easting$",r"outlet.*easting",r"x.*coordinate"],
    "northing":[r"^northing$",r"outlet.*northing",r"y.*coordinate"],
    "lat":[r"^lat$",r"latitude"],"lon":[r"^lon$",r"^long$",r"longitude"],
    "spill_count":[r"spill.*count",r"annual.*spill.*count",r"count.*spill",r"number.*spill",r"spill.*frequency"],
    "total_duration_hours":[r"spill.*duration",r"annual.*duration",r"total.*duration",r"duration.*hours",r"duration.*hrs"],
    "operability_percent":[r"operability",r"operation.*percent",r"edm.*percent",r"monitor.*operat"],
}


def _detect_annual_header(raw:pd.DataFrame,max_rows:int=500) -> tuple[int,int,list[str]] | None:
    best=None; n=min(max_rows,len(raw))
    for i in range(n):
        for depth in (1,2,3):
            if i+depth>n: continue
            cols=[]
            for j in range(len(raw.columns)):
                parts=[]
                for r in range(i,i+depth):
                    v=raw.iat[r,j]
                    if pd.notna(v) and str(v).strip(): parts.append(str(v).strip())
                cols.append(" ".join(dict.fromkeys(parts)))
            norm=[snake(x) for x in cols if x]
            idish=any(any(re.search(p,v) for p in ID_PATTERNS+NAME_PATTERNS) for v in norm)
            coord=any(any(k in v for k in ["grid","ngr","easting","northing","latitude","longitude"]) for v in norm)
            outcome=any(any(k in v for k in ["spill","duration","operability","edm"]) for v in norm)
            score=(4 if idish else 0)+(2 if coord else 0)+(2 if outcome else 0)+min(len(norm),12)/12-0.05*(depth-1)
            if idish and (coord or outcome):
                cand=(score,i,depth,cols)
                if best is None or cand[0]>best[0]: best=cand
    return None if best is None else (best[1],best[2],best[3])


def _annual_to_frame(df:pd.DataFrame,path:Path,sheet:str,year:int|None,operator_hint:str) -> pd.DataFrame | None:
    df=df.dropna(how="all").copy(); df.columns=[str(c).strip() for c in df.columns]
    mapped={k:_find_col(df.columns,pats) for k,pats in _ANNUAL_PATTERNS.items()}
    if not mapped["native_site_id"] and not mapped["site_name"]: return None
    operator=infer_operator(sheet)
    if operator=="UNKNOWN": operator=infer_operator(str(path))
    if operator=="UNKNOWN": operator=operator_hint
    out=pd.DataFrame(index=df.index); out["operator"]=operator; out["annual_year"]=year
    for k,c in mapped.items(): out[k]=df[c] if c else pd.NA
    out["native_site_id"]=out.native_site_id.astype("string").str.strip(); out["site_name"]=out.site_name.astype("string").str.strip()
    out["site_key"]=np.where(out.native_site_id.notna()&out.native_site_id.fillna("").str.len().gt(0),out.operator+"|ID|"+out.native_site_id.fillna("").map(norm_id),out.operator+"|NAME|"+out.site_name.fillna("").map(norm_text))
    for c in ["easting","northing","lat","lon","spill_count","total_duration_hours","operability_percent"]: out[c]=pd.to_numeric(out[c],errors="coerce")
    for idx,row in out.iterrows():
        e,n=row.easting,row.northing
        if pd.isna(e) or pd.isna(n):
            gv=row.grid_reference; conv=os_grid_ref_to_en("" if pd.isna(gv) else str(gv))
            if conv: e,n=conv;out.at[idx,"easting"]=e;out.at[idx,"northing"]=n
        if (pd.isna(row.lat) or pd.isna(row.lon)) and pd.notna(e) and pd.notna(n):
            try: lat,lon=en_to_wgs84(e,n);out.at[idx,"lat"]=lat;out.at[idx,"lon"]=lon
            except Exception: pass
    out["source_file"]=str(path.relative_to(project_root()));out["source_sheet"]=sheet
    return out


def _read_annual_candidate(path:Path) -> list[tuple[str,pd.DataFrame,int]]:
    suffix=path.suffix.lower(); result=[]
    if suffix==".csv":
        text,enc=_decode_sample(path); lines=text.splitlines()[:500]; best=None
        for delim in [",",";","\t","|"]:
            rows=[]
            for line in lines:
                try: rows.append(next(csv.reader([line],delimiter=delim)))
                except Exception: rows.append([])
            width=max([len(r) for r in rows] or [0])
            if width==0: continue
            raw=pd.DataFrame([r+[None]*(width-len(r)) for r in rows])
            found=_detect_annual_header(raw)
            if found:
                h,depth,cols=found; score=len([x for x in cols if x])
                if best is None or score>best[0]: best=(score,delim,h,depth,cols)
        if best is None: return []
        _,sep,h,depth,cols=best
        if depth==1:
            df=pd.read_csv(path,encoding=enc,sep=sep,skiprows=h,header=0,engine="python",dtype="string",on_bad_lines="warn")
        else:
            raw=pd.read_csv(path,encoding=enc,sep=sep,header=None,engine="python",dtype="string",on_bad_lines="warn")
            df=raw.iloc[h+depth:].copy();df.columns=cols[:len(df.columns)]
        result.append(("",df,h)); return result
    if suffix in {".xlsx",".xlsm",".xls"}:
        book=pd.ExcelFile(path,engine="openpyxl")
        for sh in book.sheet_names:
            try:
                raw=pd.read_excel(path,sheet_name=sh,header=None,nrows=500,engine="openpyxl",dtype=object)
                found=_detect_annual_header(raw)
                if found is None: continue
                h,depth,cols=found
                if depth==1: df=pd.read_excel(path,sheet_name=sh,header=h,engine="openpyxl",dtype=object)
                else:
                    full=pd.read_excel(path,sheet_name=sh,header=None,engine="openpyxl",dtype=object);df=full.iloc[h+depth:].copy();df.columns=cols[:len(df.columns)]
                result.append((sh,df,h))
            except Exception: continue
        return result
    return []


def canonicalise_annual() -> pd.DataFrame:
    root=project_root();src=root/"01_raw"/"edm_annual";ext=root/"02_interim"/"edm_annual_extracted";files=_extract_archives(src,ext)
    if not files: raise FileNotFoundError("No annual EDM files found. Run acquisition or place official ZIPs in 01_raw/edm_annual.")
    frames=[];audit=[]
    for path in files:
        context=str(path.relative_to(root));year=infer_year(context);oph=infer_operator(context)
        try:
            candidates=_read_annual_candidate(path)
            if not candidates:
                audit.append({"file":str(path.relative_to(root)),"sheet":"","year":year,"operator":oph,"rows":0,"accepted":False,"error":"No annual site table/header detected"});continue
            for sh,df,h in candidates:
                try:
                    f=_annual_to_frame(df,path,sh,year,oph)
                    accepted=f is not None and len(f)>0
                    audit.append({"file":str(path.relative_to(root)),"sheet":sh,"year":year,"operator":oph,"rows":0 if f is None else len(f),"accepted":accepted,"header_row":h})
                    if accepted: frames.append(f)
                except Exception as e:
                    audit.append({"file":str(path.relative_to(root)),"sheet":sh,"year":year,"operator":oph,"rows":0,"accepted":False,"error":f"{type(e).__name__}: {e}"})
        except Exception as e:
            audit.append({"file":str(path.relative_to(root)),"sheet":"","year":year,"operator":oph,"rows":0,"accepted":False,"error":f"{type(e).__name__}: {e}"})
    save_table(pd.DataFrame(audit),root/"09_logs"/"annual_schema_audit.csv")
    if not frames: raise RuntimeError("No annual EDM site tables could be canonicalised; inspect 09_logs/annual_schema_audit.csv")
    out=pd.concat(frames,ignore_index=True)
    out=out[(out.native_site_id.fillna("").str.len()>0)|(out.site_name.fillna("").str.len()>0)].copy()
    # deterministic removal of exact duplicate rows introduced by duplicated sheets/files
    dedup_cols=[c for c in ["operator","annual_year","native_site_id","site_name","grid_reference","easting","northing","spill_count","total_duration_hours","operability_percent"] if c in out]
    if dedup_cols: out=out.drop_duplicates(dedup_cols,keep="first")
    years=sorted(pd.to_numeric(out.annual_year,errors="coerce").dropna().astype(int).unique())
    missing_years=sorted(set(range(2020,2026))-set(years))
    coverage=out.groupby(["annual_year","operator"],dropna=False).size().reset_index(name="rows")
    save_table(coverage,root/"09_logs"/"annual_operator_inventory.csv")
    if missing_years:
        raise RuntimeError(f"Annual EDM canonicalisation is missing required years {missing_years}; inspect 09_logs/annual_schema_audit.csv")
    save_table(out,root/"02_interim"/"edm_annual_canonical.csv")
    return out
