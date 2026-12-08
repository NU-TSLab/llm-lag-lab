import sys, re
import pymupdf
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (DictionaryObject, NameObject, ArrayObject, FloatObject,
    NumberObject, TextStringObject, StreamObject, BooleanObject)

src, dst = sys.argv[1], sys.argv[2]
SZ = 14.0

# 1) locate option lines with PyMuPDF
doc = pymupdf.open(src)
targets = []  # (page_index, name, label, rect in PDF coords)
q = 0
for pno, page in enumerate(doc):
    H = page.rect.height
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            lines.append((l["bbox"], "".join(s["text"] for s in l["spans"])))
    lines.sort(key=lambda x: (x[0][1], x[0][0]))
    for bbox, t in lines:
        m = re.match(r"問(\d+)\.", t)
        if m and bbox[0] < 50:
            q = int(m.group(1)); continue
        m = re.match(r"([a-d])\)", t.strip())
        if m and 50 < bbox[0] < 60 and q:
            cy = H - (bbox[1] + bbox[3]) / 2          # flip to PDF y-up
            x1 = bbox[0] - 3
            targets.append((pno, f"Q{q:02d}_{m.group(1)}", f"問{q} {m.group(1)}",
                            (x1 - SZ, cy - SZ/2, x1, cy + SZ/2)))
assert len(targets) == 100, len(targets)

# 2) build fields with pypdf, vector appearance streams (no font dependency)
w = PdfWriter(clone_from=src)

def stream(writer, content):
    s = StreamObject()
    s._data = content.encode()
    s.update({NameObject("/Type"): NameObject("/XObject"),
              NameObject("/Subtype"): NameObject("/Form"),
              NameObject("/BBox"): ArrayObject([FloatObject(0), FloatObject(0), FloatObject(SZ), FloatObject(SZ)]),
              NameObject("/Resources"): DictionaryObject()})
    return writer._add_object(s)

box = f"q 1 1 1 rg 0 0 {SZ} {SZ} re f 1 w 0.25 0.25 0.3 RG 0.5 0.5 {SZ-1} {SZ-1} re S Q\n"
boxd = f"q 0.85 0.9 1 rg 0 0 {SZ} {SZ} re f 1 w 0.25 0.25 0.3 RG 0.5 0.5 {SZ-1} {SZ-1} re S Q\n"
check = ("q 0.05 0.3 0.8 RG 2.2 w 1 J 1 j "
         "3 7.2 m 5.8 4 l 11.2 10.6 l S Q\n")
ap_off, ap_on = stream(w, box), stream(w, box + check)
ap_offd, ap_ond = stream(w, boxd), stream(w, boxd + check)

fields = ArrayObject()
for pno, name, label, (x0, y0, x1, y1) in targets:
    page = w.pages[pno]
    f = DictionaryObject({
        NameObject("/Type"): NameObject("/Annot"),
        NameObject("/Subtype"): NameObject("/Widget"),
        NameObject("/FT"): NameObject("/Btn"),
        NameObject("/Ff"): NumberObject(0),
        NameObject("/T"): TextStringObject(name),
        NameObject("/TU"): TextStringObject(label),
        NameObject("/Rect"): ArrayObject([FloatObject(round(v, 2)) for v in (x0, y0, x1, y1)]),
        NameObject("/F"): NumberObject(4),
        NameObject("/V"): NameObject("/Off"),
        NameObject("/AS"): NameObject("/Off"),
        NameObject("/DA"): TextStringObject("/ZaDb 0 Tf 0.05 0.3 0.8 rg"),
        NameObject("/MK"): DictionaryObject({
            NameObject("/BC"): ArrayObject([FloatObject(0.25), FloatObject(0.25), FloatObject(0.3)]),
            NameObject("/BG"): ArrayObject([FloatObject(1), FloatObject(1), FloatObject(1)]),
            NameObject("/CA"): TextStringObject("4")}),
        NameObject("/BS"): DictionaryObject({NameObject("/W"): NumberObject(1), NameObject("/S"): NameObject("/S")}),
        NameObject("/AP"): DictionaryObject({
            NameObject("/N"): DictionaryObject({NameObject("/Yes"): ap_on, NameObject("/Off"): ap_off}),
            NameObject("/D"): DictionaryObject({NameObject("/Yes"): ap_ond, NameObject("/Off"): ap_offd})}),
        NameObject("/P"): page.indirect_reference,
    })
    ref = w._add_object(f)
    if "/Annots" not in page:
        page[NameObject("/Annots")] = ArrayObject()
    page["/Annots"].append(ref)
    fields.append(ref)

def font(base):
    return w._add_object(DictionaryObject({NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject(base)}))
w._root_object[NameObject("/AcroForm")] = DictionaryObject({
    NameObject("/Fields"): fields,
    NameObject("/NeedAppearances"): BooleanObject(False),
    NameObject("/DA"): TextStringObject("/Helv 0 Tf 0 g"),
    NameObject("/DR"): DictionaryObject({NameObject("/Font"): DictionaryObject({
        NameObject("/Helv"): font("/Helvetica"), NameObject("/ZaDb"): font("/ZapfDingbats")})}),
})
w.write(dst)
print("ok", len(fields))
