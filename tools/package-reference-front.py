#!/usr/bin/env python3
"""Package private fitted data, source references and verified angle previews into an offline viewer."""
import argparse,base64,mimetypes
from pathlib import Path
def data(path):
    return 'data:'+(mimetypes.guess_type(str(path))[0] or 'image/png')+';base64,'+base64.b64encode(path.read_bytes()).decode()
def main():
    ap=argparse.ArgumentParser()
    for name in ['payload','front_reference','right_reference','front','left','right','out']:ap.add_argument(name,type=Path)
    a=ap.parse_args();root=Path(__file__).parent
    s=(root/'reference-face-cpu-viewer-v5.html').read_text()
    values={'__FACE_PAYLOAD__':a.payload.read_text(),'__CPU_RENDERER__':(root/'reference-face-cpu.js').read_text(),'__FRONT_REFERENCE__':data(a.front_reference),'__REFERENCE_DATA__':data(a.right_reference),'__FRONT_PREVIEW__':data(a.front),'__LEFT_PREVIEW__':data(a.left),'__RIGHT_PREVIEW__':data(a.right)}
    for key,val in values.items():s=s.replace(key,val)
    a.out.write_text(s)
if __name__=='__main__':main()
