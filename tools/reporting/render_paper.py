"""Typeset the local Markdown working manuscript and its scientific figures."""
from pathlib import Path
import os
import re
import subprocess
import sys
from xml.sax.saxutils import escape, quoteattr
from PIL import Image as Raster

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Image, Spacer, Table, TableStyle, KeepTogether)

root=Path(os.environ.get('RNA_JEV_WORKSPACE',Path.cwd())).resolve(); folder=root/'交接文档/paper'
records=root/'交接文档/records/2026-12-03_bprna_review'
src=folder/'2026-12-04-position-specific-energy-evidence.md'
out=folder/'2026-12-04-position-specific-energy-evidence.pdf'
fonts=Path(os.environ.get('RNA_JEV_REPORT_FONTS','/System/Library/Fonts/Supplemental'))
staging=root/'.gap_work/meeting_20261203'
staging.mkdir(parents=True,exist_ok=True)
equation=staging/'objective.png'
subprocess.run([os.environ.get('RNA_JEV_PLOT_PYTHON','python3'),str(Path(__file__).with_name('render_equation.py')),str(equation)],check=True)
for nm,file in [('Body','Georgia.ttf'),('Body-B','Georgia Bold.ttf'),('Body-I','Georgia Italic.ttf'),
                ('Sans','Arial.ttf'),('Sans-B','Arial Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(nm,str(fonts/file)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Body-B',italic='Body-I',boldItalic='Body-B')
pdfmetrics.registerFontFamily('Sans',normal='Sans',bold='Sans-B',italic='Sans',boldItalic='Sans-B')
col=colors.HexColor
def sty(name,font,size,lead,**kw):
    return ParagraphStyle(name,fontName=font,fontSize=size,leading=lead,textColor=col('#1D3440'),**kw)
styles={'title':sty('Title','Sans-B',26,30,spaceAfter=14),'h2':sty('H2','Sans-B',16,20,spaceBefore=11,spaceAfter=7,keepWithNext=1),
        'h3':sty('H3','Sans-B',12,16,spaceBefore=9,spaceAfter=6,keepWithNext=1),
        'p':sty('Body','Body',10.25,15,spaceAfter=7.5,allowWidows=0,allowOrphans=0),
        'meta':sty('Meta','Sans',9.3,13,spaceAfter=9.5),'caption':sty('Caption','Sans',9.1,12.5,spaceBefore=4,spaceAfter=10),
        'th':sty('TableHead','Sans-B',8.2,10.8),
        'td':sty('TableBody','Sans',8.6,11),'num':sty('TableNumber','Sans',8.6,11,alignment=TA_RIGHT)}
styles['th'].textColor=colors.white
doc=SimpleDocTemplate(str(out),pagesize=A4,leftMargin=52,rightMargin=52,topMargin=54,bottomMargin=51,
                      title=src.read_text().splitlines()[0].removeprefix('# ').strip(),author='RNA-JEV research project')
W=A4[0]-104
def markup(s):
    s=escape(s)
    s=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',lambda m: '<a href='+quoteattr(m[2])+' color="#14677A">'+m[1]+'</a>' if m[2].startswith('https://') else m[1],s)
    s=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',s)
    s=s.replace('$10^{-7}$','10<super>−7</super>')
    s=re.sub(r'\$([a-zA-Z])\$',r'<i>\1</i>',s)
    return s
def para(s,kind='p'): return Paragraph(markup(s),styles[kind])
def figure(stem,label,caption):
    file=records/(stem+'.png')
    with Raster.open(file) as bitmap: iw,ih=bitmap.size
    im=Image(str(file),width=W,height=W*ih/iw)
    return KeepTogether([im,Paragraph('<b>'+label+'</b> '+escape(caption),styles['caption'])])
def table(lines):
    vals=[[x.strip() for x in ln.strip('|').split('|')] for ln in lines if not re.fullmatch(r'[|: \-]+',ln)]
    n=len(vals[0]); first=(.36 if n==5 else .36)*W; widths=[first]+[(W-first)/(n-1)]*(n-1)
    cells=[[Paragraph(markup(x),styles['th'] if i==0 else styles['td'] if j==0 else styles['num']) for j,x in enumerate(row)] for i,row in enumerate(vals)]
    t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),col('#163F4C')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,col('#EDF4F4')]),
                           ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),4.5),('BOTTOMPADDING',(0,0),(-1,-1),4.5),
                           ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                           ('LINEBELOW',(0,-1),(-1,-1),.5,col('#8CA5AC'))]))
    return t
def page(c,_):
    w,h=A4;c.saveState();c.setFillColor(col('#496672'));c.setFont('Sans',8)
    c.drawString(52,h-30,'RNA SECONDARY STRUCTURE  /  RESEARCH MANUSCRIPT')
    c.drawRightString(w-52,h-30,'4 DECEMBER 2026');c.setStrokeColor(col('#C7D8DA'));c.line(52,h-38,w-52,h-38)
    c.drawString(52,28,'Internal evidence draft');c.drawRightString(w-52,28,str(c.getPageNumber()));c.restoreState()
flow=[];lines=src.read_text().splitlines();i=0
while i<len(lines):
    ln=lines[i].strip();i+=1
    if not ln:continue
    if ln.startswith('|'):
        rows=[ln]
        while i<len(lines) and lines[i].startswith('|'):rows.append(lines[i]);i+=1
        flow.extend([table(rows),Spacer(1,7)]);continue
    if ln=='$$':
        while i<len(lines) and lines[i].strip()!='$$':i+=1
        i+=1
        file=equation
        with Raster.open(file) as bitmap: iw,ih=bitmap.size
        im=Image(str(file),width=W*.90,height=W*.90*ih/iw)
        flow.extend([im,Spacer(1,8)]);continue
    if ln.startswith('### '):flow.append(para(ln[4:],'h3'));continue
    if ln.startswith('## '):flow.append(para(ln[3:],'h2'));continue
    if ln.startswith('# '):flow.append(para(ln[2:],'title'));continue
    flow.append(para(ln,'meta' if ln.startswith('**Internal research manuscript') else 'p'))
    if '[Label audit and figure]' in ln:
        flow.append(figure('figure_label_agreement','Figure 1.','Frozen predictions under two reference versions. Panel A reports pooled F1 and panel B reports the fraction of each reference-pair subset recovered. The project-derived reference inherits information from released BPfold predictions.'))
    if '[Pairwise effects with intervals]' in ln:
        flow.append(figure('figure_family_effects','Figure 2.','Difference in family-mean F1 for aligned energy compared with the indicated control. Each point summarizes one representative per held-out family. Intervals use paired family resampling.'))
    if '[Deep family comparison]' in ln:
        flow.append(figure('figure_supervised_families','Figure 3.','Results from 4,846 molecules in 346 development families. Panel A shows three jointly fitted heads and CONTRAfold. Panel B compares aligned energy with the indicated control, either during joint training or after fixing the same deep pair score. Intervals resample families.'))
    if '[Earlier experimental comparisons]' in ln:
        flow.append(figure('figure_earlier_experimental','Figure 4.','Earlier experimental development cohort, 181 RNAs in 86 groups. Panel a shows per-group mean and pooled pair F1. The fixed empty prediction has zero pooled F1. Panel b shows paired group-mean differences and 95% group-bootstrap intervals. The dotted line marks the registered gain of 0.02.'))
doc.build(flow,onFirstPage=page,onLaterPages=page)
print(out)
