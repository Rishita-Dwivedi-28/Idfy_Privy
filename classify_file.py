"""
classify_file.py - run the REAL pipeline on one file and show how it was decided and what it cost.

    python classify_file.py sample_files/pdf_scan_1.pdf
    python classify_file.py sample_files/          (every file in a folder)

Real: text extraction, Tesseract OCR, thumbnail model, validated rules, text model, thresholds, cost measurement.
Simulated: the LLM. If a document would reach the LLM, this script reports "ESCALATE TO LLM" and its estimated cost
instead of calling anything.
"""
import sys, os, time, zipfile, tempfile, warnings
warnings.filterwarnings("ignore")
import numpy as np
import docpipe as D, run_eval as E
from docpipe import CLASSES

EXT2FMT={"pdf":"pdf_text","jpg":"jpg","jpeg":"jpg","png":"png","tif":"tiff","tiff":"tiff","docx":"docx","xlsx":"xlsx","eml":"eml","msg":"msg",
         "txt":"txt","pptx":"pptx","rtf":"rtf","csv":"csv","zip":"zip"}

class DemoLLM:                       # the LLM is simulated: report the escalation instead of calling anything
    def __call__(self, y, amb, junk=False): return -2

def build_entry(path, pca, tl):
    """same stage executors as the batch run; returns the cache-entry dict the cascade consumes"""
    fmt=EXT2FMT[path.rsplit(".",1)[-1].lower()]; tz=0.0
    if fmt=="zip":
        t0=time.perf_counter(); z=zipfile.ZipFile(path); nm=max(z.infolist(),key=lambda i:i.file_size).filename
        path=z.extract(nm,tempfile.mkdtemp()); fmt=EXT2FMT[nm.rsplit(".",1)[-1].lower()]; tz=time.perf_counter()-t0
    e={}
    if fmt in ("jpg","png","tiff"): e["route"]="scan"; e["t_extract"]=tz
    else:
        tx,ts=D.run_digital(path,fmt); e["t_extract"]=ts+tz
        e["route"]="scan" if (fmt=="pdf_text" and len(tx.strip())<30) else "digital"
        if fmt=="pdf_text" and e["route"]=="scan": fmt="pdf_scan"
        if e["route"]=="digital": e["text"]=tx
    if e["route"]=="scan":
        img,e["t_load"]=D.load_scan_image(path,fmt)
        t0=time.perf_counter(); e["thumb_p"]=[float(x) for x in tl.predict_proba(pca.transform(D.thumb_feat(img).reshape(1,-1)))[0]]; e["t_thumb"]=time.perf_counter()-t0
        tx,e["t_ocr_a"]=D.run_ocr(img,0.28); e["text_a"]=tx
        tx,e["t_ocr"]=D.run_ocr(img,0.55); e["text"]=tx
    return e,fmt

def main(targets):
    S=E.load(); pca,tl=S["m"]["thumb"]; casc=E.make_cascade(S,llm=DemoLLM())
    files=[]
    for t in targets: files+= [os.path.join(t,f) for f in sorted(os.listdir(t)) if f.rsplit(".",1)[-1].lower() in EXT2FMT] if os.path.isdir(t) else [t]
    print(f"{'file':28s} {'route':8s} {'decided at':12s} {'label':32s} {'est. cost Rs':>12s}")
    for f in files:
        e,fmt=build_entry(f,pca,tl); pred,cost,stage,br=casc.classify({"label":-1,"amb":0,"unreadable":0},e)
        label={-2:"ESCALATE TO LLM (simulated)",-1:"HUMAN REVIEW"}.get(pred) or CLASSES[pred]
        print(f"{os.path.basename(f):28s} {e['route']:8s} {stage:12s} {label:32s} {cost:12.5f}")
if __name__=="__main__": main(sys.argv[1:] or ["sample_files"])
