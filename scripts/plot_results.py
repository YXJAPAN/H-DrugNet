"""Data-linked single-panel draft figures; explicit incomplete-CV labels."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(summary, qa_tools=None):
    records=list(csv.DictReader(summary.open()));out=summary.parent/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':7,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    qa=Path(qa_tools or os.environ.get('HDRUGNET_FIGURE_QA',''))
    if qa_tools or os.environ.get('HDRUGNET_FIGURE_QA'):sys.path.insert(0,str(qa))
    audits=[]
    for scene in sorted({r['scene'] for r in records}):
        rows=[r for r in records if r['scene']==scene and r['metric']=='rmse']
        fig,ax=plt.subplots(figsize=(max(3.5,.85*len(rows)),3.3))
        labels=[r['variant'].replace('_',' ') for r in rows]
        for i,r in enumerate(rows):
            mean=float(r['mean']);sd=float(r['sample_sd']) if r['sample_sd'] else None
            ax.errorbar(i,mean,yerr=sd,fmt='o',color='#476D8E' if r['variant']=='main' else '#777777',capsize=3)
        ax.set_xticks(range(len(rows)),labels,rotation=55,ha='right',rotation_mode='anchor');ax.set_ylabel('Observed-pair RMSE')
        counts=', '.join(sorted({r['n_folds'] for r in rows}))
        complete=all(r['complete_10fold']=='True' for r in rows)
        ax.set_title(f'{scene.capitalize()}; completed folds per method: {counts}\n'+('Ten-fold mean ± SD' if complete else 'Partial results; error bars show SD when n > 1'),fontsize=7)
        fig.tight_layout();stem=out/f'{scene}_rmse'
        if qa_tools or os.environ.get('HDRUGNET_FIGURE_QA'):
            from audit_panel_alignment import require_matplotlib_panel_alignment
            require_matplotlib_panel_alignment(fig,json_out=str(stem)+'.alignment.json',strict=True)
        else:
            Path(str(stem)+'.alignment.json').write_text(json.dumps({'status':'NOT_APPLICABLE','reason':'Single-panel figure; external final QA unavailable'}))
        fig.savefig(str(stem)+'.pdf');fig.savefig(str(stem)+'.svg');fig.savefig(str(stem)+'.png',dpi=600)
        fig.savefig(str(stem)+'.tiff',dpi=600);plt.close(fig)
        for tool,extra in [('audit_pdf_text.py',[]),('audit_figure_collisions.py',['--json-out',str(stem)+'.collision.json','--overlay-pdf',str(stem)+'.collision.pdf'])]:
            if (qa/tool).exists():
                result=subprocess.run([sys.executable,str(qa/tool),str(stem)+'.pdf',*extra],capture_output=True,text=True)
                audits.append({'figure':str(stem.name),'tool':tool,'returncode':result.returncode,'output':result.stdout+result.stderr})
                if result.returncode:raise RuntimeError(f'Figure QA did not pass: {tool}; {result.stdout}; {result.stderr}')
        audits.append({'figure':stem.name,'source_rows':rows,'status':'DRAFT_REQUIRES_HUMAN_FINAL_SIZE_REVIEW',
                       'contract':'One quantitative panel shows observed-pair RMSE and across-fold SD. No claim of complete CV when fewer than10folds. No p-values or superiority annotations.'})
    (out/'figure_manifest.json').write_text(json.dumps(audits,indent=2))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--summary',type=Path,required=True);parser.add_argument('--qa-tools',type=Path)
    args=parser.parse_args();print(plot(args.summary,args.qa_tools))
